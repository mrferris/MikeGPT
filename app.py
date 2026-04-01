"""
MikeGPT Flask Backend
"""

from flask import (
    Flask,
    request,
    jsonify,
    send_from_directory,
    Response,
    stream_with_context,
    session,
)
from functools import wraps
from model import Model
import config
import os
import argparse
import hashlib
import json
import secrets
import shutil
import yaml
from pathlib import Path
from datetime import datetime
import resource
import sqlite3
import re
import string
import sys
import subprocess
import threading

app = Flask(__name__, static_folder="static")
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(16))

ADMIN_PASSWORD = None  # Set via --admin-password flag or ADMIN_PASSWORD env var
TRAINING_HISTORY_PATH = Path(__file__).parent / "data" / "training_history.yml"
CONVERSATIONS_DIR = Path(__file__).parent / "data" / "conversations"


def load_training_history():
    """Load training history from YAML file."""
    if not TRAINING_HISTORY_PATH.exists():
        return {"steps": []}
    with open(TRAINING_HISTORY_PATH) as f:
        return yaml.safe_load(f) or {"steps": []}


def save_training_step(step_data: dict):
    """Append a training step to the YAML file."""
    history = load_training_history()
    step_data["id"] = len(history["steps"]) + 1
    history["steps"].append(step_data)
    TRAINING_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_HISTORY_PATH, "w") as f:
        yaml.dump(history, f, default_flow_style=False)


def safe_conversation_path(session_id):
    """Return a safe file path for a session, or None if the ID is invalid."""
    # Sanitize: only allow alphanumeric, underscore, hyphen
    safe_id = "".join(c for c in session_id if c.isalnum() or c in ("_", "-"))
    if not safe_id:
        return None
    filepath = CONVERSATIONS_DIR / f"{safe_id}.json"
    # Verify resolved path is within CONVERSATIONS_DIR
    if not filepath.resolve().is_relative_to(CONVERSATIONS_DIR.resolve()):
        return None
    return filepath


def save_conversation(session_id, history, user_agent=None):
    """Persist a conversation to disk."""
    CONVERSATIONS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = safe_conversation_path(session_id)
    if not filepath:
        return
    now = datetime.now().isoformat()
    # Preserve created_at and user_agent from first save
    created_at = now
    existing_ua = None
    if filepath.exists():
        try:
            existing = json.loads(filepath.read_text())
            created_at = existing.get("created_at", now)
            existing_ua = existing.get("user_agent")
        except (json.JSONDecodeError, KeyError):
            pass
    filepath.write_text(json.dumps({
        "session_id": session_id,
        "created_at": created_at,
        "updated_at": now,
        "history": history,
        "user_agent": existing_ua or user_agent,
    }, indent=2))


def admin_required(f):
    """Decorator to require admin authentication."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("admin"):
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated


# Initialize model
model = None

# Store conversation history per session (in production, use a proper session store)
conversations = {}


@app.route("/api/generate", methods=["POST"])
def generate():
    """
    Generate and stream responses one by one.

    Streams Server-Sent Events (SSE) with each response as it's generated.

    If auto_start=True, MikeGPT sends the first message (no user message required).
    """
    data = request.json
    user_message = data.get("message", "").strip()
    session_id = data.get("session_id", "default")
    history = data.get("history", "")
    auto_start = data.get("auto_start", False)

    # If not auto_start, require a user message
    if not auto_start and not user_message:
        return jsonify({"error": "No message provided"}), 400

    def generate_stream():
        try:
            # Get conversation history for this session
            nonlocal history
            if not history and session_id in conversations:
                history = conversations[session_id]

            # Start building new history
            if auto_start:
                # MikeGPT starts first: use <|ConversationStart|><|Me|> as the prompt
                new_history = "<|ConversationStart|><|Me|>"
                prompt_for_model = new_history
            else:
                # Normal mode: user sends first message
                if not history:
                    new_history = f"<|ConversationStart|><|Them|>{user_message}"
                else:
                    new_history = history + f"<|Them|>{user_message}"
                prompt_for_model = new_history

            # Stream each response as it's generated
            for response, token_ids in model.generate_response_stream(
                history if not auto_start else "",
                user_message,
                auto_start=auto_start,
                auto_start_prompt=prompt_for_model if auto_start else None,
            ):
                # Update history for this response
                if response.startswith("<|") and response.endswith("|>"):
                    new_history += f"{response}"
                else:
                    if auto_start and new_history == "<|ConversationStart|><|Me|>":
                        # First response in auto_start mode, don't add another <|Me|>
                        new_history += f"{response}"
                    else:
                        new_history += f"<|Me|>{response}"

                # Send this response immediately with token IDs
                print(
                    f"[generate] Sending response='{response}' with token_ids={token_ids}"
                )
                yield f"data: {json.dumps({'response': response, 'token_ids': token_ids})}\n\n"

            # Save final history
            conversations[session_id] = new_history
            save_conversation(session_id, new_history, request.headers.get("User-Agent"))

            # Send final message with updated history
            yield f"data: {json.dumps({'done': True, 'history': new_history})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream_with_context(generate_stream()), mimetype="text/event-stream"
    )


@app.route("/api/reset", methods=["POST"])
def reset():
    """Reset conversation history for a session."""
    data = request.json
    session_id = data.get("session_id", "default")

    if session_id in conversations:
        del conversations[session_id]

    return jsonify({"success": True})


@app.route("/api/training-history", methods=["GET"])
def get_training_history():
    """Return all training history."""
    return jsonify(load_training_history())


@app.route("/api/checkpoints", methods=["GET"])
def list_checkpoints():
    """List available model checkpoints."""
    from model import Model

    # The per-step yougpt checkpoints (named <Name>GPT_step_N) come first — these are what
    # the emulator-band phones switch between — then any legacy .pt checkpoints.
    checkpoints = _yougpt_step_checkpoints() + Model.list_checkpoints()
    # Add current checkpoint info
    current = model.current_checkpoint if model else None
    return jsonify({"checkpoints": checkpoints, "current": current})


@app.route("/api/switch-model", methods=["POST"])
def switch_model():
    """Hot-swap to a different checkpoint."""
    global model
    from pathlib import Path

    data = request.json
    checkpoint_path = data.get("checkpoint_path")

    if not checkpoint_path or not Path(checkpoint_path).exists():
        return jsonify({"error": "Invalid checkpoint path"}), 400

    # yougpt step checkpoints ({model,optimizer,iteration}) load via artisinal-lm's
    # load_checkpoint (model-only) — the same proven path activate-model uses. reload_checkpoint's
    # raw torch.load + GRPO-optimizer restore is only valid for the legacy .pt GRPO format.
    if os.path.basename(checkpoint_path).startswith("checkpoint_step_"):
        try:
            model = Model(checkpoint_path=checkpoint_path)
        except Exception as e:  # noqa: BLE001 — surface the real reason to the UI
            return jsonify({"error": f"Could not load checkpoint: {e}"}), 500
    else:
        model.reload_checkpoint(checkpoint_path)
    return jsonify({"success": True, "loaded": checkpoint_path})


@app.route("/api/beam-tree", methods=["POST"])
def beam_tree():
    """
    Generate a beam search tree for token exploration.

    Expects JSON: {"prompt": str, "k": int, "n": int}
    Returns: Tree structure with top K tokens at each of N levels
    """
    data = request.json
    prompt = data.get("prompt", "").strip()
    k = data.get("k", 5)
    n = data.get("n", 5)  # Default to 5 levels for performance

    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    # Sanity check to prevent exponential explosion
    if k > 500:
        return jsonify({"error": "k must be <= 500"}), 400
    if n > 10:
        return (
            jsonify(
                {
                    "error": "n must be <= 10 for full tree generation. Use lazy loading for deeper trees."
                }
            ),
            400,
        )

    try:
        raw = data.get("raw", False)
        tree = model.build_beam_tree(prompt, k=k, n=n, raw=raw)
        return jsonify(tree)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/expand-depth", methods=["POST"])
def expand_depth():
    """
    Extend the tree depth by one layer for specific nodes.

    Expects JSON: {
        "prompt": str,
        "nodes": [
            {
                "path": [token_id, ...],  # path to this node
                "token_id": int  # the node itself
            },
            ...
        ],
        "k": int  # how many children to generate per node
    }
    Returns: Map of node paths to their children
    """
    data = request.json
    prompt = data.get("prompt", "").strip()
    nodes_to_expand = data.get("nodes", [])
    k = data.get("k", 5)

    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400

    try:
        # Encode prompt once, not per-node
        prompt_tokens = model.tokenizer.encode(prompt)
        if len(prompt_tokens) > model.context_length:
            prompt_tokens = prompt_tokens[-model.context_length :]

        # Build all token sequences and path keys upfront
        sequences = []
        path_keys = []
        for node_info in nodes_to_expand:
            path = node_info["path"]
            node_token_id = node_info["token_id"]

            tokens = list(prompt_tokens)
            tokens.extend(path)
            tokens.append(node_token_id)

            # Truncate to context length once
            if len(tokens) > model.context_length:
                tokens = tokens[-model.context_length :]

            sequences.append(tokens)
            path_keys.append(",".join(map(str, path + [node_token_id])))

        # Batched forward pass — cached nodes are served from cache, only
        # uncached nodes hit the GPU.  Full distributions are stored so
        # subsequent requests with larger k need zero GPU work.
        batch_results = model.get_top_k_cached_batch(sequences, path_keys, prompt, k=k)

        result = {}
        for path_key, top_tokens in zip(path_keys, batch_results):
            children = []
            for token_id, token_str, probability in top_tokens:
                children.append(
                    {
                        "token_id": token_id,
                        "token_str": token_str,
                        "probability": probability,
                        "cumulative_prob": probability,  # Will be updated by frontend
                        "depth": 0,  # Will be updated by frontend
                        "children": None,  # Will be loaded lazily
                    }
                )
            result[path_key] = children

        # Peak RSS in MB (macOS ru_maxrss is bytes, Linux is KB)
        import sys
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak_kb / 1024 if sys.platform == 'linux' else peak_kb / (1024 * 1024)
        cache_entries = len(model._probs_cache)
        cache_mb = sum(t.nelement() * t.element_size() for pair in model._probs_cache.values() for t in pair) / (1024 * 1024)
        print(f"[memory] Peak RSS: {peak_mb:.1f} MB | probs_cache: {cache_entries} entries, {cache_mb:.1f} MB")

        return jsonify({"children_map": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/grpo-generate", methods=["POST"])
def grpo_generate():
    """
    Generate 8 responses for GRPO ranking via streaming SSE.

    Expects JSON:
    {
        "prompt": str,
        "temperature": float (optional, default 1.0),
        "top_k": int (optional),
        "top_p": float (optional),
        "use_top_k": bool (optional, default False)
    }

    Streams:
    - { index: 0-7, token: "...", done: false } per token
    - { index: 0-7, done: true, full_response: "...", tokens: [...] } when response complete
    - { all_done: true, responses: [...] } when all 8 complete
    """
    data = request.json
    prompt_text = data.get("prompt", "").strip()
    temperature = data.get("temperature", 1.0)
    top_k = data.get("top_k", 5)
    top_p = data.get("top_p", 0.9)
    use_top_k = data.get("use_top_k", False)

    if not prompt_text:
        return jsonify({"error": "No prompt provided"}), 400

    def generate_stream():
        try:
            responses = []
            seen_texts = set()
            full_prompt = f"<|ConversationStart|><|Them|>{prompt_text}<|Me|>"
            max_attempts = 24  # Prevent infinite loops if model is too deterministic

            attempts = 0
            while len(responses) < 8 and attempts < max_attempts:
                attempts += 1
                model.prime(full_prompt)
                current_response = ""
                response_tokens = []
                max_tokens = 100

                for _ in range(max_tokens):
                    token = model.next_token(
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        use_top_k=use_top_k,
                    )

                    # Get the token ID from the last position in current_tokens
                    token_id = int(model.current_tokens[0, -1].item())
                    response_tokens.append(token_id)

                    # Check for stop tokens
                    if token in [
                        "<|Me|>",
                        "<|Them|>",
                        "<|endoftext|>",
                        "<|ConversationStart|>",
                    ]:
                        # Remove the stop token from the list
                        response_tokens.pop()
                        break

                    current_response += token

                # Check for duplicates before adding
                response_text = current_response.strip()
                if response_text in seen_texts:
                    # Duplicate, skip and try again
                    continue

                # Unique response - add it and stream to frontend
                seen_texts.add(response_text)
                i = len(responses)

                # Stream tokens for this response (decode each token individually)
                for tid in response_tokens:
                    token_str = model.tokenizer.decode([tid])
                    yield f"data: {json.dumps({'index': i, 'token': token_str, 'done': False})}\n\n"

                # Send completion for this response
                responses.append({"text": response_text, "tokens": response_tokens})
                yield f"data: {json.dumps({'index': i, 'done': True, 'full_response': response_text, 'tokens': response_tokens})}\n\n"

            # Send final message with all responses
            yield f"data: {json.dumps({'all_done': True, 'responses': responses})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream_with_context(generate_stream()), mimetype="text/event-stream"
    )


@app.route("/api/train", methods=["POST"])
def train():
    """
    Unified training endpoint for both pair and group modes.

    Expects JSON:
    {
        "prompt": str,
        "responses": [[int, ...], ...],  # Token ID sequences for each response
        "rewards": [float, ...]          # Reward for each response
    }

    Returns probability changes for each response.
    """
    data = request.json
    prompt_text = data.get("prompt", "")
    responses = data.get("responses", [])
    rewards = data.get("rewards", [])

    if not prompt_text or not responses or not rewards:
        return jsonify({"error": "Missing required fields"}), 400

    if len(responses) != len(rewards):
        return jsonify({"error": "responses and rewards must have same length"}), 400

    try:
        # Tokenize the prompt
        prompt_tokens = model.tokenizer.encode(prompt_text)

        # Call unified training step (loops until target KL reached)
        training_result = model.do_training_step(
            prompt=prompt_tokens, responses=responses, rewards=rewards
        )

        probability_changes = training_result["probability_changes"]
        l2_diff = training_result["l2_diff"]
        kl_divergence = training_result["kl_divergence"]
        steps_taken = training_result["steps_taken"]

        # Determine type based on group size
        train_type = "pair" if len(responses) == 2 else "group"

        # Decode responses to text for display
        response_texts = [model.tokenizer.decode(r) for r in responses]

        # Save to persistent training history
        history = load_training_history()
        step_num = len(history["steps"]) + 1

        checkpoint_name = f"step_{step_num}"

        save_training_step(
            {
                "timestamp": datetime.now().isoformat(),
                "type": train_type,
                "prompt": prompt_text,
                "responses": responses,
                "response_texts": response_texts,
                "rewards": rewards,
                "probability_changes": probability_changes,
                "l2_diff": l2_diff,
                "kl_divergence": kl_divergence,
                "steps_taken": steps_taken,
                "checkpoint": checkpoint_name,
            }
        )

        # Save checkpoint for this training step
        checkpoint_path = model.save_checkpoint(checkpoint_name)

        return jsonify(
            {
                "success": True,
                "prompt_length": len(prompt_tokens),
                "probability_changes": probability_changes,
                "l2_diff": l2_diff,
                "kl_divergence": kl_divergence,
                "steps_taken": steps_taken,
                "checkpoint_saved": checkpoint_name,
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    """Authenticate for admin dashboard."""
    if not ADMIN_PASSWORD:
        return jsonify({"error": "Admin not configured"}), 403
    if request.json.get("password") == ADMIN_PASSWORD:
        session["admin"] = True
        return jsonify({"success": True})
    return jsonify({"error": "Invalid password"}), 401


@app.route("/api/admin/training-steps", methods=["GET"])
@admin_required
def admin_training_steps():
    """Return training steps with checkpoint status."""
    history = load_training_history()
    checkpoints_dir = Path(os.environ.get("CHECKPOINTS_DIR", "checkpoints"))
    for step in history["steps"]:
        cp_name = step.get("checkpoint", f"step_{step['id']}")
        cp_path = checkpoints_dir / f"{cp_name}.pt"
        step["checkpoint_exists"] = cp_path.exists()
        step["checkpoint_path"] = str(cp_path)
    return jsonify(history)


@app.route("/api/admin/conversations", methods=["GET"])
@admin_required
def admin_conversations():
    """List all saved conversations."""
    convos = []
    if CONVERSATIONS_DIR.exists():
        for f in sorted(CONVERSATIONS_DIR.glob("*.json"), reverse=True):
            try:
                data = json.loads(f.read_text())
                # Parse message count from history
                hist = data.get("history", "")
                msg_count = hist.count("<|Them|>") + hist.count("<|Me|>")
                # Extract first user message as preview
                preview = ""
                if "<|Them|>" in hist:
                    after_them = hist.split("<|Them|>")[1]
                    preview = after_them.split("<|")[0][:80]
                elif "<|Me|>" in hist:
                    after_me = hist.split("<|Me|>")[1]
                    preview = after_me.split("<|")[0][:80]
                # Parse user agent into short device label
                ua = data.get("user_agent", "")
                device = ""
                if ua:
                    if "iPhone" in ua:
                        device = "iPhone"
                    elif "iPad" in ua:
                        device = "iPad"
                    elif "Android" in ua:
                        device = "Android"
                    elif "Macintosh" in ua:
                        device = "Mac"
                    elif "Windows" in ua:
                        device = "Windows"
                    elif "Linux" in ua:
                        device = "Linux"
                convos.append({
                    "session_id": data.get("session_id", f.stem),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "message_count": msg_count,
                    "preview": preview,
                    "device": device,
                })
            except (json.JSONDecodeError, KeyError):
                continue
    return jsonify({"conversations": convos})


@app.route("/api/admin/conversations/<session_id>", methods=["GET"])
@admin_required
def admin_conversation_detail(session_id):
    """Return a single conversation's full history."""
    filepath = safe_conversation_path(session_id)
    if not filepath or not filepath.exists():
        return jsonify({"error": "Not found"}), 404
    data = json.loads(filepath.read_text())
    return jsonify(data)


@app.route("/api/conversation/<session_id>", methods=["GET"])
def get_conversation(session_id):
    """Return a conversation's history (public, for replay)."""
    filepath = safe_conversation_path(session_id)
    if not filepath or not filepath.exists():
        return jsonify({"error": "Not found"}), 404
    data = json.loads(filepath.read_text())
    return jsonify({"history": data.get("history", "")})


@app.route("/api/admin/delete-checkpoint", methods=["POST"])
@admin_required
def admin_delete_checkpoint():
    """Soft-delete a checkpoint (remove file, keep training step record)."""
    step_id = request.json.get("step_id")
    if not step_id:
        return jsonify({"error": "step_id required"}), 400

    history = load_training_history()
    step = next((s for s in history["steps"] if s["id"] == step_id), None)
    if not step:
        return jsonify({"error": "Step not found"}), 404

    # Delete the checkpoint file
    cp_name = step.get("checkpoint", f"step_{step_id}")
    checkpoints_dir = Path(os.environ.get("CHECKPOINTS_DIR", "checkpoints"))
    cp_path = checkpoints_dir / f"{cp_name}.pt"
    if cp_path.exists():
        cp_path.unlink()

    # Mark as deleted in training history
    step["deleted"] = True
    with open(TRAINING_HISTORY_PATH, "w") as f:
        yaml.dump(history, f, default_flow_style=False)

    return jsonify({"success": True})


@app.route("/api/admin/rollback", methods=["POST"])
@admin_required
def admin_rollback():
    """Rollback model to a specific training step's checkpoint."""
    step_id = request.json.get("step_id")
    if not step_id:
        return jsonify({"error": "step_id required"}), 400

    history = load_training_history()
    step = next((s for s in history["steps"] if s["id"] == step_id), None)
    if not step:
        return jsonify({"error": "Step not found"}), 404

    cp_name = step.get("checkpoint", f"step_{step_id}")
    checkpoints_dir = Path(os.environ.get("CHECKPOINTS_DIR", "checkpoints"))
    cp_path = checkpoints_dir / f"{cp_name}.pt"

    if not cp_path.exists():
        return jsonify({"error": "Checkpoint file not found (deleted?)"}), 404

    model.reload_checkpoint(str(cp_path))
    return jsonify({"success": True, "loaded": str(cp_path)})


@app.route("/api/admin/rollback-pretrained", methods=["POST"])
@admin_required
def admin_rollback_pretrained():
    """Rollback model to the base pretrained checkpoint."""
    checkpoints_dir = Path(os.environ.get("CHECKPOINTS_DIR", "checkpoints"))
    cp_path = checkpoints_dir / "pretrained.pt"
    if not cp_path.exists():
        return jsonify({"error": "pretrained.pt not found"}), 404
    model.reload_checkpoint(str(cp_path))
    return jsonify({"success": True, "loaded": str(cp_path)})


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/you")
def you():
    # Never cache this page (disk cache OR bfcache), so typing the URL / revisiting always
    # loads it fresh and replays the "You…GPT" intro animation — even when you can't
    # hard-refresh (e.g. a typed-URL navigation).
    resp = send_from_directory("static", "you.html")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.route("/mike-rl")
def drive():
    return send_from_directory("static", "drive.html")


@app.route("/admin")
def admin():
    return send_from_directory("static", "admin.html")


@app.route("/api/config", methods=["GET"])
def get_user_config():
    cfg = config.get_config()
    return jsonify(
        {
            "name": cfg.get("name"),
            "onboarded": bool(cfg.get("name")),
            "app_name": config.app_name(cfg),
        }
    )


@app.route("/api/onboard", methods=["POST"])
def onboard():
    data = request.get_json(silent=True) or {}
    raw = data.get("name", "")
    # Keep letters/spaces/hyphens/apostrophes, collapse whitespace, cap length.
    name = "".join(c for c in raw if c.isalpha() or c in " -'").strip()
    name = " ".join(name.split())[:40]
    if not name:
        return jsonify({"error": "A first name is required."}), 400
    cfg = config.set_name(name)
    return jsonify(
        {
            "name": cfg.get("name"),
            "onboarded": True,
            "app_name": config.app_name(cfg),
        }
    )


# ---------------------------------------------------------------------------
# iMessage extraction (merged from data_dashboard.py)
# ---------------------------------------------------------------------------

# Path(s) to chat.db file(s); populated from the --db flag at startup.
DB_PATHS = []

# Self address used to filter out conversations with yourself.
# TODO(M2): drive this from per-user config instead of a hardcoded placeholder.
SELF_ADDRESS = "PUT_YOUR_PHONE_NUMBER_HERE"

REACTION_PATTERNS = re.compile(
    r"^(Loved|Liked|Laughed at|Disliked|Questioned|Emphasized) ", re.DOTALL
)
REACTION_REMOVAL_PATTERN = re.compile(
    r"^Removed an? (heart|like|dislike|laugh|question mark|exclamation|sticker) from ",
    re.DOTALL,
)
URL_PATTERN = re.compile(r"https?://\S+")

ME_PATTERN = "<|Me|>"
THEM_PATTERN = "<|Them|>"

PRINTABLE = set(string.printable)


# Where a Finder-made snapshot of the Messages DB lives. The snapshot is a frozen
# read-only copy (deleted once training finishes) so the macOS-protected live
# chat.db never has to be readable by the terminal at all.
DB_COPY_DIR = os.path.abspath(os.path.join("data", "imessage_snapshot"))
DB_COPY_PATH = os.path.join(DB_COPY_DIR, "chat.db")


def _db_access_problem():
    """None if any configured chat.db is readable, else a dict describing why:
    {"error": "messages_access", ...} when macOS TCC is denying reads, or
    {"error": "db_missing", ...} when the file genuinely isn't there."""
    # A snapshot (Finder-copied or manually dragged in) counts as a source until
    # training completes and deletes it.
    if os.path.exists(DB_COPY_PATH) and DB_COPY_PATH not in DB_PATHS:
        DB_PATHS.append(DB_COPY_PATH)
    denied, missing = [], []
    for db_path in DB_PATHS:
        try:
            with open(db_path, "rb") as f:
                f.read(16)  # SQLite header — enough to prove readability
            return None
        except PermissionError:
            denied.append(db_path)
        except FileNotFoundError:
            # Without Full Disk Access, TCC hides ~/Library/Messages entirely
            # (stat -> EPERM -> "not found"); chat.db exists on any Mac that has
            # ever opened Messages, so a "missing" default path is really a denial.
            if sys.platform == "darwin" and "/Library/Messages/" in db_path:
                denied.append(db_path)
            else:
                missing.append(db_path)
        except OSError:
            denied.append(db_path)
    if denied:
        return {"error": "messages_access", "paths": denied}
    return {"error": "db_missing", "paths": missing}


def _finder_copy_messages_db():
    """Ask Finder — which can always read ~/Library/Messages — to duplicate chat.db
    (plus -wal/-shm if present) into DB_COPY_DIR. Only needs a one-click Automation
    permission ("Terminal would like to control Finder"): no Full Disk Access, no
    settings pane, no terminal relaunch. Blocks until the user answers the dialog."""
    src = os.path.expanduser("~/Library/Messages")
    files = ["chat.db", "chat.db-wal", "chat.db-shm"]
    os.makedirs(DB_COPY_DIR, exist_ok=True)
    file_list = ", ".join(f'"{os.path.join(src, n)}"' for n in files)
    script = f'''
    tell application "Finder"
        repeat with f in {{{file_list}}}
            try
                duplicate (POSIX file (f as string) as alias) to (POSIX file "{DB_COPY_DIR}" as alias) with replacing
            end try
        end repeat
    end tell
    '''
    try:
        r = subprocess.run(["osascript", "-e", script],
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {"ok": False, "timeout": True}
    except Exception as e:
        print(f"[data] Finder copy failed to run: {e}", file=sys.stderr)
        return {"ok": False}
    if r.returncode == 0 and os.path.exists(DB_COPY_PATH):
        if DB_COPY_PATH not in DB_PATHS:
            DB_PATHS.append(DB_COPY_PATH)
        return {"ok": True}
    # -1743 = the user clicked "Don't Allow" (now or previously — the denial is
    # remembered), which osascript reports without ever showing a dialog again.
    denied = "-1743" in (r.stderr or "")
    if not denied:
        print(f"[data] Finder copy failed: {(r.stderr or '').strip()}", file=sys.stderr)
    return {"ok": False, "denied": denied}


def _cleanup_db_snapshot():
    """Delete the Messages snapshot — an unprotected copy of someone's entire
    message history shouldn't outlive the training run that needed it."""
    if DB_COPY_PATH in DB_PATHS:
        DB_PATHS.remove(DB_COPY_PATH)
    for name in ("chat.db", "chat.db-wal", "chat.db-shm"):
        try:
            os.remove(os.path.join(DB_COPY_DIR, name))
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"[data] could not remove snapshot {name}: {e}", file=sys.stderr)


def _connect_db(db_path):
    """Open a Messages DB for reading; the snapshot additionally gets
    immutable=1 since it's a frozen copy nothing else will ever write to."""
    if os.path.abspath(db_path) == DB_COPY_PATH:
        return sqlite3.connect(f"file:{DB_COPY_PATH}?mode=ro&immutable=1", uri=True)
    return sqlite3.connect(db_path)


# Running tally of messages whose attributedBody couldn't be parsed. Callers snapshot
# this before/after a scan and report a single summary line instead of per-message spam.
_attributed_skip_count = 0


def extract_text(row_text, row_attributed, rowid=None):
    """Get clean message text from iMessage DB row."""
    # First try the plain text field
    if row_text and row_text.strip():
        return row_text.strip()

    if not row_attributed:
        return None

    try:
        # Method 1: Try PyObjC approach
        from Foundation import NSData, NSKeyedUnarchiver

        # Convert bytes to NSData
        ns_data = NSData.dataWithBytes_length_(row_attributed, len(row_attributed))

        # Try the newer unarchiver API first
        try:
            attributed_string = (
                NSKeyedUnarchiver.unarchivedObjectOfClass_fromData_error_(
                    None, ns_data, None
                )[0]
            )
        except:
            # Fall back to older API
            unarchiver = NSKeyedUnarchiver.alloc().initForReadingWithData_(ns_data)
            if unarchiver is None:
                raise Exception(
                    "NSKeyedUnarchiver.alloc().initForReadingWithData_() returned None"
                )
            unarchiver.setRequiresSecureCoding_(False)
            attributed_string = unarchiver.decodeObjectForKey_("root")
            unarchiver.finishDecoding()

        if attributed_string is None:
            raise Exception("attributedBody extraction returned None")

        # Get the plain string from the attributed string
        text = attributed_string.string()

        if text:
            return text.strip()
        else:
            raise Exception("attributedBody.string() was empty")

    except Exception:
        # Method 2: Fallback to binary parsing with proper understanding of NSKeyedArchiver format
        try:
            text_bytes = row_attributed
            decoded = text_bytes.decode("utf-8", errors="ignore")

            import re

            # In NSKeyedArchiver binary plist format:
            # Strings have a length prefix like: +<char> where the char encodes length
            # The actual message text comes AFTER this prefix
            #
            # Pattern: NSString<binary markers>+<length_char><optional_junk>ACTUAL_TEXT
            #
            # Strategy: Find NSString markers, skip past any +<char> prefix, extract text

            # Find all potential text chunks after NSString markers
            parts = decoded.split("NSString")

            candidates = []
            for part in parts[1:]:  # Skip first part (before any NSString)
                # Skip short parts (likely just metadata)
                if len(part) < 10:
                    continue

                # Remove binary junk from the beginning (control chars)
                cleaned = re.sub(r"^[\x00-\x1f\x7f-\x9f]+", "", part)

                # Remove the length prefix pattern: +<single char><optional replacement char>
                # This handles: +: +g +# etc.
                cleaned = re.sub(r"^\+[\x00-\x7f][\ufffd\uFFFD]*", "", cleaned)

                # Also remove any other common binary prefix patterns
                cleaned = re.sub(r"^[\x80-\xff]+", "", cleaned)

                # Now extract the actual message text (stop at next control char or metadata marker)
                match = re.match(
                    r"^([^\x00-\x08\x0b-\x0c\x0e-\x1f]+?)(?:[\x00-\x1f]|__kIM|NSDictionary|NSNumber|NSMutable|bplist|\$)",
                    cleaned,
                    re.UNICODE,
                )

                if match:
                    text = match.group(1).strip()

                    # Validate it looks like real message text
                    if len(text) < 5:
                        continue

                    # Must have letters/numbers/emojis
                    if not re.search(r"[\w😀-🙏🌀-🗿]", text, re.UNICODE):
                        continue

                    # Reject if it's mostly metadata
                    if any(
                        marker in text
                        for marker in ["NSString", "NSData", "streamtyped", "__kIM"]
                    ):
                        continue

                    candidates.append(text)

            # Return the longest valid candidate
            if candidates:
                # Sort by length, prefer longer messages
                candidates.sort(key=lambda x: len(x), reverse=True)
                return candidates[0]

        except Exception:
            pass

        # Fallback parsing failed or returned nothing — count it and skip quietly.
        # These are almost always attachment-only / tapback / app messages that carry
        # no real text; the caller prints a single summary count.
        global _attributed_skip_count
        _attributed_skip_count += 1
        return None


def _collect_messages_by_contact(wanted_contacts):
    """
    Single pass over every database, returning {contact_id: [ {role,text,date}, … ]}
    for the requested contacts. Scanning the DBs once (instead of once per contact,
    which is what the old per-contact rescan did) is the main data-gen speedup.
    """
    global _attributed_skip_count
    skip_start = _attributed_skip_count

    by_contact = {}
    seen = {}  # contact_id -> set of (date, is_from_me, text) keys, to dedup

    for db_path in DB_PATHS:
        if not os.path.exists(db_path):
            continue

        try:
            conn = _connect_db(db_path)
            cursor = conn.cursor()

            # Get all 1-on-1 chat IDs
            cursor.execute("""
                SELECT chat.ROWID
                FROM chat
                JOIN chat_handle_join chj ON chat.ROWID = chj.chat_id
                GROUP BY chat.ROWID
                HAVING COUNT(chj.handle_id) = 1
            """)
            chat_ids = [row[0] for row in cursor.fetchall()]

            for chat_id in chat_ids:
                cursor.execute(
                    """
                    SELECT
                        message.ROWID,
                        datetime(message.date/1000000000 + strftime('%s','2001-01-01'), 'unixepoch') as message_date,
                        handle.id as sender,
                        message.text,
                        message.attributedBody,
                        message.is_from_me
                    FROM chat_message_join cmj
                    JOIN message ON cmj.message_id = message.ROWID
                    LEFT JOIN handle ON message.handle_id = handle.ROWID
                    WHERE cmj.chat_id = ?
                    ORDER BY message_date ASC
                """,
                    (chat_id,),
                )
                messages = cursor.fetchall()

                # Which contact does this 1-on-1 chat belong to?
                contact_match = None
                for _, _, sender, _, _, _ in messages:
                    if sender and sender != SELF_ADDRESS:
                        contact_match = sender
                        break

                if contact_match is None or contact_match not in wanted_contacts:
                    continue

                # Skip convos with yourself
                if any(m[2] == SELF_ADDRESS for m in messages if m[2]):
                    continue

                bucket = by_contact.setdefault(contact_match, [])
                seen_messages = seen.setdefault(contact_match, set())

                # Apply filters and format messages
                for rowid, date, sender, text, attrib, is_from_me in messages:
                    text = extract_text(text, attrib, rowid)

                    if not text or not re.search(r"\S", text):
                        continue
                    if URL_PATTERN.search(text):
                        continue
                    if REACTION_REMOVAL_PATTERN.match(text.strip()):
                        continue

                    # Handle reaction messages
                    reaction_match = REACTION_PATTERNS.match(text.strip())
                    if reaction_match:
                        if is_from_me:
                            # Convert my reactions to tokens
                            reaction_type = reaction_match.group(1)
                            text = f"<|{reaction_type}|>"
                        else:
                            # Skip their reactions
                            continue

                    # Remove object replacement characters and other special chars
                    text = text.replace("\ufffc", "").strip()
                    if not text or not re.search(r"\S", text):
                        continue

                    # Filter out messages with weird replacement characters (�)
                    if "\ufffd" in text or "�" in text:
                        continue

                    # Create unique key: (date, is_from_me, text)
                    # Same timestamp + sender + text = same message, regardless of DB/rowid
                    message_key = (date, is_from_me, text)
                    if message_key in seen_messages:
                        continue
                    seen_messages.add(message_key)

                    role = ME_PATTERN if is_from_me else THEM_PATTERN

                    bucket.append({"role": role, "text": text, "date": date})

            conn.close()

        except Exception as e:
            print(f"Error reading database {db_path}: {e}")
            continue

    skipped = _attributed_skip_count - skip_start
    if skipped:
        print(f"Skipped {skipped} message(s) with unreadable attributedBody.")

    return by_contact


def _finalize_conversation(conversation_messages):
    """Sort, merge rapid 'Them' bursts (≤1h), and compute auto <|ConversationStart|> indices."""
    from datetime import datetime

    conversation_messages = sorted(conversation_messages, key=lambda m: m["date"])

    merged = []
    for msg in conversation_messages:
        should_merge = False
        if merged and merged[-1]["role"] == msg["role"] and msg["role"] == THEM_PATTERN:
            # Merge only if within 1 hour of the previous 'Them' message.
            try:
                prev_time = datetime.fromisoformat(merged[-1]["date"].replace(" ", "T"))
                curr_time = datetime.fromisoformat(msg["date"].replace(" ", "T"))
                if (curr_time - prev_time).total_seconds() <= 3600:
                    should_merge = True
            except:
                pass
        if should_merge:
            merged[-1]["text"] += " " + msg["text"]
            merged[-1]["date"] = msg["date"]
        else:
            merged.append(msg)

    # Auto <|ConversationStart|>: always at the start, then after any 72h+ gap.
    auto_start_indices = [0]
    for idx in range(1, len(merged)):
        try:
            prev_date = datetime.fromisoformat(merged[idx - 1]["date"].replace(" ", "T"))
            curr_date = datetime.fromisoformat(merged[idx]["date"].replace(" ", "T"))
            if (curr_date - prev_date).total_seconds() >= 259200:
                auto_start_indices.append(idx)
        except:
            pass

    return {"messages": merged, "auto_conversation_starts": auto_start_indices}


def get_formatted_conversation(contact_id):
    """Fetch + format a single conversation (as it appears in training data)."""
    by_contact = _collect_messages_by_contact({contact_id})
    return _finalize_conversation(by_contact.get(contact_id, []))


def get_all_formatted_conversations(contact_ids):
    """Fetch + format many conversations in ONE db pass. Returns {contact_id: result}."""
    wanted = set(contact_ids)
    by_contact = _collect_messages_by_contact(wanted)
    return {cid: _finalize_conversation(by_contact.get(cid, [])) for cid in wanted}


def get_conversation_data():
    """Fetch conversation metadata for visualization from all databases."""
    all_conversations = []
    all_messages = []

    for db_path in DB_PATHS:
        if not os.path.exists(db_path):
            print(f"Warning: Database not found: {db_path}")
            continue

        try:
            conn = _connect_db(db_path)
            cursor = conn.cursor()

            # Try to connect to Contacts database for names first
            contact_names = {}
            try:
                import glob

                contacts_dbs = glob.glob(
                    os.path.expanduser(
                        "~/Library/Application Support/AddressBook/Sources/*/AddressBook-v22.abcddb"
                    )
                )
                if contacts_dbs:
                    contacts_conn = sqlite3.connect(contacts_dbs[0])
                    contacts_cursor = contacts_conn.cursor()

                    # Get contact names from the Contacts database
                    contacts_cursor.execute("""
                        SELECT ZABCDRECORD.ZUNIQUE_ID,
                               ZABCDRECORD.ZFIRSTNAME,
                               ZABCDRECORD.ZLASTNAME
                        FROM ZABCDRECORD
                        WHERE ZABCDRECORD.ZFIRSTNAME IS NOT NULL OR ZABCDRECORD.ZLASTNAME IS NOT NULL
                    """)

                    for unique_id, first_name, last_name in contacts_cursor.fetchall():
                        full_name = " ".join(filter(None, [first_name, last_name]))
                        if full_name:
                            contact_names[unique_id] = full_name

                    contacts_conn.close()
                    print(f"   Loaded {len(contact_names)} contact names")
            except Exception as e:
                print(f"   Note: Could not load contact names: {e}")

            # Get all 1-on-1 conversations with message counts and time ranges
            # Filter out conversations with yourself
            cursor.execute(
                """
                SELECT
                    h.id as contact,
                    h.person_centric_id,
                    COUNT(m.ROWID) as message_count,
                    MIN(datetime(m.date/1000000000 + strftime('%s','2001-01-01'), 'unixepoch')) as first_message,
                    MAX(datetime(m.date/1000000000 + strftime('%s','2001-01-01'), 'unixepoch')) as last_message,
                    SUM(CASE WHEN m.is_from_me = 1 THEN 1 ELSE 0 END) as sent_count,
                    SUM(CASE WHEN m.is_from_me = 0 THEN 1 ELSE 0 END) as received_count
                FROM chat c
                JOIN chat_handle_join chj ON c.ROWID = chj.chat_id
                JOIN handle h ON chj.handle_id = h.ROWID
                JOIN chat_message_join cmj ON c.ROWID = cmj.chat_id
                JOIN message m ON cmj.message_id = m.ROWID
                WHERE c.ROWID IN (
                    SELECT chat.ROWID
                    FROM chat
                    JOIN chat_handle_join chj ON chat.ROWID = chj.chat_id
                    GROUP BY chat.ROWID
                    HAVING COUNT(chj.handle_id) = 1
                )
                AND h.id != ?
                GROUP BY h.id
                HAVING message_count > 5 AND sent_count > 0
                ORDER BY message_count DESC
            """,
                (SELF_ADDRESS,),
            )

            conversations = []
            matched_count = 0
            for row in cursor.fetchall():
                contact, person_id, msg_count, first_msg, last_msg, sent, received = row

                # Try to get the contact name
                display_name = contact
                if person_id and person_id in contact_names:
                    display_name = f"{contact_names[person_id]} ({contact})"
                    matched_count += 1

                conversations.append(
                    {
                        "contact": display_name,
                        "messageCount": msg_count,
                        "firstMessage": first_msg,
                        "lastMessage": last_msg,
                        "sentCount": sent,
                        "receivedCount": received,
                    }
                )

            if contact_names:
                print(
                    f"   Matched {matched_count}/{len(conversations)} contacts with names"
                )

            # Also get all messages for timeline density
            cursor.execute("""
                SELECT
                    h.id as contact,
                    datetime(m.date/1000000000 + strftime('%s','2001-01-01'), 'unixepoch') as message_date,
                    m.is_from_me
                FROM chat c
                JOIN chat_handle_join chj ON c.ROWID = chj.chat_id
                JOIN handle h ON chj.handle_id = h.ROWID
                JOIN chat_message_join cmj ON c.ROWID = cmj.chat_id
                JOIN message m ON cmj.message_id = m.ROWID
                WHERE c.ROWID IN (
                    SELECT chat.ROWID
                    FROM chat
                    JOIN chat_handle_join chj ON chat.ROWID = chj.chat_id
                    GROUP BY chat.ROWID
                    HAVING COUNT(chj.handle_id) = 1
                )
                AND h.id IN (
                    SELECT h2.id
                    FROM chat c2
                    JOIN chat_handle_join chj2 ON c2.ROWID = chj2.chat_id
                    JOIN handle h2 ON chj2.handle_id = h2.ROWID
                    JOIN chat_message_join cmj2 ON c2.ROWID = cmj2.chat_id
                    JOIN message m2 ON cmj2.message_id = m2.ROWID
                    GROUP BY h2.id
                    HAVING COUNT(m2.ROWID) > 5
                )
                ORDER BY message_date ASC
            """)

            messages = []
            for row in cursor.fetchall():
                contact, msg_date, is_from_me = row
                messages.append(
                    {"contact": contact, "date": msg_date, "fromMe": bool(is_from_me)}
                )

            all_conversations.extend(conversations)
            all_messages.extend(messages)
            conn.close()

        except Exception as e:
            print(f"Error reading database {db_path}: {e}")
            continue

    # Merge conversations with the same contact
    contact_map = {}

    for conv in all_conversations:
        contact = conv["contact"]
        if contact not in contact_map:
            contact_map[contact] = conv
        else:
            # Merge with existing entry
            existing = contact_map[contact]
            existing["messageCount"] += conv["messageCount"]
            existing["sentCount"] += conv["sentCount"]
            existing["receivedCount"] += conv["receivedCount"]

            # Update first message if this one is earlier
            if conv["firstMessage"] and (
                not existing["firstMessage"]
                or conv["firstMessage"] < existing["firstMessage"]
            ):
                existing["firstMessage"] = conv["firstMessage"]

            # Update last message if this one is later
            if conv["lastMessage"] and (
                not existing["lastMessage"]
                or conv["lastMessage"] > existing["lastMessage"]
            ):
                existing["lastMessage"] = conv["lastMessage"]

    # Convert back to list and sort by message count
    merged_conversations = list(contact_map.values())
    merged_conversations.sort(key=lambda x: x["messageCount"], reverse=True)

    # Calculate total messages and add percentage to each conversation
    total_messages = sum(conv["messageCount"] for conv in merged_conversations)
    for conv in merged_conversations:
        conv["percentage"] = (
            (conv["messageCount"] / total_messages * 100) if total_messages > 0 else 0
        )

    return {"conversations": merged_conversations, "messages": all_messages}


@app.route("/api/data/conversations", methods=["GET"])
def data_conversations():
    """List 1-on-1 iMessage conversations with metadata (for the data view)."""
    problem = _db_access_problem()
    if problem:
        return jsonify(problem), 403
    return jsonify(get_conversation_data())


@app.route("/api/data/copy-messages-db", methods=["POST"])
def copy_messages_db_route():
    """Snapshot ~/Library/Messages via Finder. Blocks until the user answers the
    one-time "Terminal would like to control Finder" dialog."""
    if _db_access_problem() is None:
        return jsonify({"ok": True, "already": True})
    return jsonify(_finder_copy_messages_db())


@app.route("/api/data/open-snapshot-folder", methods=["POST"])
def open_snapshot_folder_route():
    """Open the snapshot folder in Finder for the manual drag-in fallback."""
    os.makedirs(DB_COPY_DIR, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.run(["open", DB_COPY_DIR], check=False)
    return jsonify({"opened": True})


@app.route("/api/data/conversation/<path:contact_id>", methods=["GET"])
def data_conversation_detail(contact_id):
    """Return one conversation formatted exactly as it appears in training data."""
    return jsonify(get_formatted_conversation(contact_id))


TEXT_DATA_DIR = "data/text_data"
TRAIN_DATASET_PATH = os.path.join(TEXT_DATA_DIR, "imessages_dataset.txt")
VAL_DATASET_PATH = os.path.join(TEXT_DATA_DIR, "imessages_validation.txt")

# Vocab / model config (mirrors model.py; kept here so the pipeline can size things
# without importing torch).
VOCAB_SIZE = 8192
VOCAB_DIR = "vocab"
# Where build-vocab writes before the vocab is content-addressed into vocab/<sha>.json.
VOCAB_STAGING = f"vocab/staging_vocab_{VOCAB_SIZE}.json"
MERGES_STAGING = f"vocab/staging_merges_{VOCAB_SIZE}.pkl"
_ARCH = {"d_model": 256, "d_ff": 1344, "num_layers": 4}

# Encoded training data (uint16 .npy) the model trains on.
ENCODED_DIR = "data/encoded"
TRAIN_LOG_PATH = "data/last_train.log"   # full output of the most recent training run (for crash diagnosis)
TRAIN_NPY_PATH = os.path.join(ENCODED_DIR, "train.npy")
# Records the sha256 of the vocab that encoded train.npy, so the train step trains
# against exactly that vocab and the checkpoint's fingerprint matches the data.
ENCODED_VOCAB_SHA_PATH = os.path.join(ENCODED_DIR, "vocab_sha.txt")


def _vocab_paths(sha):
    """Content-addressed vocab file paths for a given sha256."""
    return os.path.join(VOCAB_DIR, f"{sha}.json"), os.path.join(VOCAB_DIR, f"{sha}.pkl")

# Training run config (current MikeGPT architecture; tunable). d_model/d_ff/layers
# live in _ARCH above; these are the run knobs the "Begin Training" step uses.
TRAIN_NUM_HEADS = 4
TRAIN_CONTEXT_LENGTH = 256
TRAIN_BATCH_SIZE = 32
TRAIN_STEPS = 1600


def _training_device():
    """Pick the training device: Apple-Silicon GPU (mps) if available, else cpu."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 — torch missing/old: fall back to cpu
        pass
    return "cpu"


def write_conversations_to_file(contacts, output_file, conversation_starts):
    """Write the selected conversations to `output_file` in training-data format.

    Inserts <|ConversationStart|> at manual + auto (start / 72h-gap) indices and
    terminates each conversation with <|endoftext|>. Returns the character count.
    """
    total_chars = 0
    all_convos = get_all_formatted_conversations(contacts)  # one DB pass for all contacts
    with open(output_file, "w", encoding="utf-8") as f:
        for contact_id in contacts:
            result = all_convos.get(contact_id)
            if not result:
                continue
            messages = result["messages"]
            if not messages:
                continue

            all_start_indices = set(conversation_starts.get(contact_id, [])) | set(
                result["auto_conversation_starts"]
            )

            final_messages = []
            for idx, msg in enumerate(messages):
                if idx in all_start_indices:
                    final_messages.append({"role": "", "text": "<|ConversationStart|>"})
                final_messages.append(msg)

            for msg in final_messages:
                text = f"{msg['role']}{msg['text']}" if msg["role"] else msg["text"]
                f.write(text)
                total_chars += len(text)

            f.write("<|endoftext|>")
            total_chars += len("<|endoftext|>")
    return total_chars


def estimate_param_count(vocab_size):
    """Total transformer parameters for the given vocab size (matches model.py arch)."""
    d, f, layers = _ARCH["d_model"], _ARCH["d_ff"], _ARCH["num_layers"]
    return (
        2 * vocab_size * d  # token embedding + output head
        + layers * (4 * d * d + 3 * d * f + 2 * d)  # attention + SwiGLU + 2 norms
        + d  # final norm
    )


@app.route("/api/data/generate-dataset", methods=["POST"])
def generate_dataset():
    """
    Generate training and validation data files based on selected conversations and custom tokens.
    Request body should contain:
    - selected_contacts: list of contact IDs to include in training
    - validation_contacts: list of contact IDs to include in validation
    - conversation_starts: dict mapping contact_id -> list of message indices where to insert <|ConversationStart|>
    """
    data = request.json
    selected_contacts = data.get("selected_contacts", [])
    validation_contacts = data.get("validation_contacts", [])
    conversation_starts = data.get("conversation_starts", {})

    os.makedirs(TEXT_DATA_DIR, exist_ok=True)
    write_conversations_to_file(
        selected_contacts, TRAIN_DATASET_PATH, conversation_starts
    )
    if validation_contacts:
        write_conversations_to_file(
            validation_contacts, VAL_DATASET_PATH, conversation_starts
        )

    return jsonify(
        {
            "success": True,
            "training_file": TRAIN_DATASET_PATH,
            "validation_file": VAL_DATASET_PATH if validation_contacts else None,
            "training_count": len(selected_contacts),
            "validation_count": len(validation_contacts),
        }
    )


@app.route("/api/pipeline/build-vocab", methods=["POST"])
def pipeline_build_vocab():
    """
    Stream (SSE) the first half of the Create-ThemGPT pipeline: write the training
    dataset, surface the top emojis, train the BPE vocab, then reveal the full vocab.

    Body: {selected_contacts, conversation_starts}. Everything runs locally.
    """
    data = request.get_json(silent=True) or {}
    selected_contacts = data.get("selected_contacts", [])
    conversation_starts = data.get("conversation_starts", {})
    repo_dir = os.path.dirname(os.path.abspath(__file__))

    def stream():
        try:
            # 1) Write the training dataset from the selected conversations.
            os.makedirs(TEXT_DATA_DIR, exist_ok=True)
            chars = write_conversations_to_file(
                selected_contacts, TRAIN_DATASET_PATH, conversation_starts
            )
            yield f"data: {json.dumps({'stage': 'dataset', 'done': True, 'chars': chars})}\n\n"

            # 2) Emojis (cheap pure-text pass). Only the emojis I actually send (mine,
            #    >= threshold) become single-token specials; the rest fall back to bytes.
            #    This is exactly the vocab's emoji-token set — and what we display.
            from tokenization import my_emoji_tokens

            mine = my_emoji_tokens(TRAIN_DATASET_PATH)
            emoji_count = len(mine)  # == number of emoji special tokens in the vocab
            top = [[e, c] for e, c in mine[:40]]
            yield f"data: {json.dumps({'stage': 'emojis', 'emojis': top, 'total': len(mine)})}\n\n"

            # 3) Train the BPE vocab AND encode the dataset in a subprocess (isolates
            #    multiprocessing.Pool). Encoding writes data/encoded/train.npy — the
            #    uint16 array the model trains on.
            yield f"data: {json.dumps({'stage': 'vocab', 'status': 'training'})}\n\n"

            # Emit the KNOWN base tokens up front (10 specials + my emojis + 256 bytes)
            # so the UI can render them immediately and then stream the merges on top —
            # the vocabulary visibly builds up, no bulk re-render at the end.
            base_specials = [
                "<|endoftext|>", "<|Me|>", "<|Them|>", "<|ConversationStart|>",
                "<|Loved|>", "<|Liked|>", "<|Laughed at|>", "<|Disliked|>",
                "<|Questioned|>", "<|Emphasized|>",
            ]
            base = [[i, t, "special"] for i, t in enumerate(base_specials)]
            for j, (e, _c) in enumerate(mine):
                base.append([10 + j, e, "emoji"])
            byte0 = 10 + emoji_count
            for b in range(256):
                base.append([byte0 + b, bytes([b]).decode("utf-8", errors="replace"), "byte"])
            yield f"data: {json.dumps({'stage': 'vocab', 'status': 'base', 'base': base, 'vocabSize': VOCAB_SIZE})}\n\n"

            os.makedirs("vocab", exist_ok=True)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-u",  # unbuffered: stream the encode-phase prints live (they don't
                           # self-flush like the BPE progress does), so the ~6s "Encoding"
                           # step actually shows instead of arriving all at once at exit.
                    "tokenization.py",
                    TRAIN_DATASET_PATH,
                    "--vocab-size",
                    str(VOCAB_SIZE),
                    "--output-vocab",
                    VOCAB_STAGING,
                    "--output-merges",
                    MERGES_STAGING,
                    "--encoded-output-dir",
                    ENCODED_DIR,
                ],
                cwd=repo_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            output_tail = []  # keep recent output so we can explain a failure
            for line in proc.stdout:  # forward progress from the tokenizer subprocess
                line = line.strip()
                if not line:
                    continue
                output_tail.append(line)
                del output_tail[:-40]  # keep only the last 40 lines
                if line.startswith("PROGRESS merges "):
                    try:
                        _, _, done, total = line.split()
                        yield f"data: {json.dumps({'stage': 'vocab', 'status': 'training', 'merges': int(done), 'maxMerges': int(total)})}\n\n"
                    except ValueError:
                        pass
                elif line.startswith("TOKEN "):
                    # A newly-created merge token — stream it so the UI reveals the
                    # vocabulary building up live.
                    try:
                        _, tid, tok_hex = line.split()
                        token = bytes.fromhex(tok_hex).decode("utf-8", errors="replace")
                        yield f"data: {json.dumps({'stage': 'vocab', 'status': 'training', 'token': token, 'id': int(tid)})}\n\n"
                    except ValueError:
                        pass
                elif line.startswith("Encoding "):
                    yield f"data: {json.dumps({'stage': 'vocab', 'status': 'encoding'})}\n\n"
                else:
                    yield f"data: {json.dumps({'stage': 'vocab', 'status': 'training', 'log': line})}\n\n"
            proc.wait()
            if proc.returncode != 0:
                detail = "\n".join(output_tail[-15:])
                print(
                    f"[pipeline] vocab training failed (exit {proc.returncode}):\n{detail}",
                    file=sys.stderr,
                )
                payload = {
                    "error": f"Vocab training failed (exit {proc.returncode})",
                    "detail": detail,
                }
                yield f"data: {json.dumps(payload)}\n\n"
                return

            # Content-address the freshly-built vocab: vocab/<sha>.json + <sha>.pkl,
            # and record which sha encoded train.npy so the train step matches it.
            staging_json = os.path.join(repo_dir, VOCAB_STAGING)
            staging_pkl = os.path.join(repo_dir, MERGES_STAGING)
            with open(staging_json, "rb") as f:
                vocab_sha = hashlib.sha256(f.read()).hexdigest()
            dst_json, dst_pkl = _vocab_paths(vocab_sha)
            shutil.copyfile(staging_json, os.path.join(repo_dir, dst_json))
            shutil.copyfile(staging_pkl, os.path.join(repo_dir, dst_pkl))
            with open(os.path.join(repo_dir, ENCODED_VOCAB_SHA_PATH), "w") as f:
                f.write(vocab_sha)

            # 4) Reveal the full vocab (id order) + computed model size.
            with open(os.path.join(repo_dir, dst_json)) as f:
                vocab_hex = json.load(f)
            byte_start = 10 + emoji_count  # 4 core + 6 reaction + emojis, then 256 bytes
            byte_end = byte_start + 256
            vocab = []
            for tid in range(len(vocab_hex)):
                raw = bytes.fromhex(vocab_hex[str(tid)])
                token = raw.decode("utf-8", errors="replace")
                if tid < 10:
                    kind = "special"
                elif tid < byte_start:
                    kind = "emoji"
                elif tid < byte_end:
                    kind = "byte"
                else:
                    kind = "merge"
                vocab.append([tid, token, kind])
            # Count the encoded training tokens (uint16 → 2 bytes each) without loading
            # the whole array.
            train_tokens = None
            npy_path = os.path.join(repo_dir, TRAIN_NPY_PATH)
            if os.path.exists(npy_path):
                import numpy as np

                train_tokens = int(np.load(npy_path, mmap_mode="r").shape[0])

            payload = {
                "stage": "vocab",
                "done": True,
                "vocab": vocab,
                "vocabSize": len(vocab),
                "params": estimate_param_count(len(vocab)),
                "trainTokens": train_tokens,
            }
            yield f"data: {json.dumps(payload)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(stream_with_context(stream()), mimetype="text/event-stream")


class TrainingRun:
    """
    A single training run, decoupled from any HTTP connection. A background thread
    reads the subprocess output into an append-only event buffer; SSE viewers replay
    that buffer from an offset and tail new events, so a dropped/reconnected browser
    never interrupts training. Only an explicit stop ends the run.
    """

    def __init__(self, proc):
        self.proc = proc
        self.events = []  # append-only list of event dicts (progress / terminal)
        self.done = False
        self._cond = threading.Condition()

    def _append(self, evt, done=False):
        with self._cond:
            self.events.append(evt)
            if done:
                self.done = True
            self._cond.notify_all()

    def snapshot(self, start):
        """Return (events_from_start, done) once there's something new or the run ends."""
        with self._cond:
            while start >= len(self.events) and not self.done:
                self._cond.wait(timeout=2)
                break  # wake to emit a heartbeat, then the caller re-snapshots
            return self.events[start:], (self.done and start + len(self.events[start:]) >= len(self.events))

    def read_loop(self):
        output_tail = []
        # Tee the full subprocess output to a file so a genuine crash is captured with its
        # traceback (the SSE buffer only keeps terminal events; this keeps everything).
        try:
            logf = open(TRAIN_LOG_PATH, "w", buffering=1)
        except Exception:
            logf = None
        for line in self.proc.stdout:
            if logf is not None:
                logf.write(line)
            line = line.strip()
            if not line:
                continue
            output_tail.append(line)
            del output_tail[:-40]
            if "PROGRESS step " in line:
                # Tolerant parse: a torch/MPS warning merged into this line (stderr is folded
                # into stdout) must not corrupt or drop the step. The regex ignores any
                # leading/trailing text around the numbers.
                m = re.search(
                    r"PROGRESS step (\d+) (\d+) loss ([-\d.eE+]+)(?: val ([-\d.eE+]+))?",
                    line,
                )
                if m:
                    evt = {
                        "stage": "train",
                        "status": "training",
                        "step": int(m.group(1)),
                        "totalSteps": int(m.group(2)),
                        "loss": float(m.group(3)),
                    }
                    if m.group(4) is not None:
                        evt["valLoss"] = float(m.group(4))
                    self._append(evt)
                else:
                    # Never silently drop a progress line — surface it so a new failure mode
                    # is diagnosable (the full raw line is already teed to TRAIN_LOG_PATH).
                    print(f"[pipeline] unparseable PROGRESS line: {line!r}", file=sys.stderr)
        self.proc.wait()
        if logf is not None:
            logf.close()
        rc = self.proc.returncode
        if rc == 0:
            self._append({"stage": "train", "done": True}, done=True)
        elif rc in (-15, -9):  # SIGTERM / SIGKILL — user stopped it (or the OS killed it)
            self._append({"stage": "train", "stopped": True}, done=True)
        else:
            detail = "\n".join(output_tail[-15:])
            print(f"[pipeline] training failed (exit {rc}); full log at {TRAIN_LOG_PATH}:\n{detail}",
                  file=sys.stderr)
            self._append({"error": f"Training failed (exit {rc})", "detail": detail}, done=True)
        # The run is over either way; don't leave a copy of the user's entire
        # message history sitting on disk. (A re-run just re-copies silently —
        # the Automation permission is remembered.)
        _cleanup_db_snapshot()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# The current training run (survives SSE disconnects; only /stop ends it).
_training_run = None


def _artisinal_dir():
    """
    Path to the artisinal-lm repo. Prefers the sibling checkout (`../artisinal-lm`, the dev
    layout) and falls back to a repo-local `./artisinal-lm` (the git submodule used by fresh
    `git clone --recursive` installs). Sibling-first means this machine's behavior is unchanged.
    """
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    sibling = os.path.join(os.path.dirname(repo_dir), "artisinal-lm")
    if os.path.isdir(sibling):
        return sibling
    return os.path.join(repo_dir, "artisinal-lm")


@app.route("/api/pipeline/train", methods=["POST"])
def pipeline_train():
    """
    Start a training run in the background and return immediately. Progress is watched
    via the separate (reconnectable) /api/pipeline/train/stream SSE endpoint. Runs
    artisinal-lm's train_model.py with the current MikeGPT architecture, locally.
    """
    global _training_run
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    artisinal_dir = _artisinal_dir()
    train_npy = os.path.join(repo_dir, TRAIN_NPY_PATH)

    if not os.path.exists(os.path.join(artisinal_dir, "train_model.py")):
        return jsonify({"error": "artisinal-lm not found (expected ../artisinal-lm or a ./artisinal-lm submodule with train_model.py)"}), 400
    if not os.path.exists(train_npy):
        return jsonify({"error": "No encoded training data. Build the vocabulary first."}), 400
    if _training_run is not None and not _training_run.done:
        return jsonify({"error": "A training run is already in progress."}), 409

    # Train against the exact vocab that encoded train.npy so the checkpoint's
    # fingerprint matches its data and resolves at inference time.
    sha_path = os.path.join(repo_dir, ENCODED_VOCAB_SHA_PATH)
    if not os.path.exists(sha_path):
        return jsonify({"error": "No vocab fingerprint for the encoded data. Rebuild the vocabulary first."}), 400
    with open(sha_path) as f:
        data_vocab_sha = f.read().strip()
    vocab_json_abs = os.path.join(repo_dir, _vocab_paths(data_vocab_sha)[0])
    if not os.path.exists(vocab_json_abs):
        return jsonify({"error": f"Archived vocab {data_vocab_sha[:12]} missing. Rebuild the vocabulary first."}), 400

    # Overridable hyperparameters (the Advanced panel). Only knobs that are safe to
    # change right now are exposed — architecture stays fixed so the trained model can
    # still load into the chat preview. Blank/missing → train_model.py's own default.
    data = request.get_json(silent=True) or {}
    # numeric knob -> (CLI flag, default). None default => omit (let train_model decide).
    NUMERIC = {
        "training_steps": ("--training-steps", TRAIN_STEPS),
        "batch_size": ("--batch-size", TRAIN_BATCH_SIZE),
        "learning_rate": ("--learning-rate", None),
        "min_learning_rate": ("--min-learning-rate", None),
        "warmup_steps": ("--warmup-steps", None),
        "weight_decay": ("--weight-decay", None),
    }
    # enum knob -> (CLI flag, allowed values, default)
    ENUM = {
        "loader": ("--loader", {"plain", "conversation"}, "plain"),
    }

    extra = []
    for key, (flag, default) in NUMERIC.items():
        val = data.get(key, default)
        if val is None or val == "":
            continue
        try:
            float(val)
        except (TypeError, ValueError):
            return jsonify({"error": f"Invalid value for {key}: {val!r}"}), 400
        extra += [flag, str(val)]
    for key, (flag, allowed, default) in ENUM.items():
        val = data.get(key, default)
        if val is None or val == "":
            continue
        if val not in allowed:
            return jsonify({"error": f"Invalid {key}: {val!r}"}), 400
        extra += [flag, str(val)]

    try:
        total_steps = int(float(data.get("training_steps") or TRAIN_STEPS))
    except (TypeError, ValueError):
        total_steps = TRAIN_STEPS

    cmd = [
        sys.executable, "-u", "train_model.py",   # unbuffered → progress streams steadily
        "--training-data-path", train_npy,
        # Fixed architecture — must match the app's model so the checkpoint loads.
        "--vocab-size", str(VOCAB_SIZE),
        "--d-model", str(_ARCH["d_model"]),
        "--d-ff", str(_ARCH["d_ff"]),
        "--num-layers", str(_ARCH["num_layers"]),
        "--num-heads", str(TRAIN_NUM_HEADS),
        "--context-length", str(TRAIN_CONTEXT_LENGTH),
        "--device", _training_device(),          # mps if available, else cpu (never cuda)
        "--run-name", "yougpt",
        "--vocab-path", vocab_json_abs,  # the vocab that encoded the data; fingerprinted into the checkpoint
        "--checkpoint-interval", "200",           # save every 200 steps → 8 checkpoints (the 8 phones)
        "--mfu-interval", str(total_steps + 1),   # skip MFU (avoids accelerator sync issues)
        "--disable-wandb", "--disable-tensorboard", "--progress-stdout",
    ] + extra
    proc = subprocess.Popen(
        cmd, cwd=artisinal_dir,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    run = TrainingRun(proc)
    run._append({"stage": "train", "status": "starting", "totalSteps": total_steps})
    threading.Thread(target=run.read_loop, daemon=True).start()
    _training_run = run
    return jsonify({"started": True, "totalSteps": total_steps})


@app.route("/api/pipeline/train/stream", methods=["GET"])
def pipeline_train_stream():
    """SSE view of the current run's progress buffer, resumable via ?from=<count>."""
    run = _training_run
    if run is None:
        return Response(
            f"data: {json.dumps({'error': 'No training run in progress.'})}\n\n",
            mimetype="text/event-stream",
        )
    try:
        start = max(0, int(request.args.get("from", 0)))
    except ValueError:
        start = 0

    def stream():
        idx = start
        while True:
            new, finished = run.snapshot(idx)
            for evt in new:
                yield f"data: {json.dumps(evt)}\n\n"
            idx += len(new)
            if not new:
                yield ": ping\n\n"  # heartbeat keeps the connection warm between steps
            if run.done and idx >= len(run.events):
                break

    return Response(
        stream_with_context(stream()),
        mimetype="text/event-stream",
        # Discourage any buffering of the event stream so progress arrives steadily.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/pipeline/train/stop", methods=["POST"])
def pipeline_train_stop():
    """Stop the in-progress training run, if any."""
    run = _training_run
    if run is not None and not run.done:
        run.stop()
        return jsonify({"stopped": True})
    return jsonify({"stopped": False})


def _latest_yougpt_checkpoint():
    """
    Path to the most recent yougpt training checkpoint, or None.

    Training writes to ../artisinal-lm/checkpoints/yougpt-<time>/checkpoint_step_N.
    Pick the newest run directory, then its highest-numbered step within it.
    """
    ckpt_root = os.path.join(_artisinal_dir(), "checkpoints")
    if not os.path.isdir(ckpt_root):
        return None
    run_dirs = [
        os.path.join(ckpt_root, d)
        for d in os.listdir(ckpt_root)
        if d.startswith("yougpt-") and os.path.isdir(os.path.join(ckpt_root, d))
    ]
    if not run_dirs:
        return None
    latest_run = max(run_dirs, key=os.path.getmtime)
    steps = []
    for f in os.listdir(latest_run):
        if f.startswith("checkpoint_step_"):
            try:
                steps.append((int(f.rsplit("_", 1)[1]), f))
            except ValueError:
                continue
    if not steps:
        return None
    _, best = max(steps, key=lambda s: s[0])
    return os.path.join(latest_run, best)


def _latest_loadable_checkpoint():
    """Newest checkpoint whose content-addressed vocab is present on disk, so it can
    actually be served. Skips legacy (no-fingerprint) and orphaned-vocab checkpoints."""
    from lm.training.utils.checkpointing import read_checkpoint_meta

    ckpt_root = os.path.join(_artisinal_dir(), "checkpoints")
    if not os.path.isdir(ckpt_root):
        return None
    run_dirs = sorted(
        (os.path.join(ckpt_root, d) for d in os.listdir(ckpt_root)
         if d.startswith("yougpt-") and os.path.isdir(os.path.join(ckpt_root, d))),
        key=os.path.getmtime, reverse=True,
    )
    for run in run_dirs:
        steps = []
        for f in os.listdir(run):
            if f.startswith("checkpoint_step_"):
                try:
                    steps.append((int(f.rsplit("_", 1)[1]), f))
                except ValueError:
                    continue
        for _, f in sorted(steps, reverse=True):
            path = os.path.join(run, f)
            sha = (read_checkpoint_meta(path) or {}).get("vocab_sha256")
            if sha and os.path.exists(os.path.join(_vocab_paths(sha)[0])) \
                    and os.path.exists(os.path.join(_vocab_paths(sha)[1])):
                return path
    return None


def _yougpt_step_checkpoints():
    """
    All step checkpoints from the most recent yougpt run, named for the switcher as
    "<Name>GPT_step_<N>" (Name = the onboarded first name). These are what the 8 phones
    can be switched between during the demo. Sorted by step ascending.
    """
    from config import app_name

    ckpt_root = os.path.join(_artisinal_dir(), "checkpoints")
    if not os.path.isdir(ckpt_root):
        return []
    run_dirs = [
        os.path.join(ckpt_root, d)
        for d in os.listdir(ckpt_root)
        if d.startswith("yougpt-") and os.path.isdir(os.path.join(ckpt_root, d))
    ]
    if not run_dirs:
        return []
    latest_run = max(run_dirs, key=os.path.getmtime)
    name = app_name()
    out = []
    for f in os.listdir(latest_run):
        if not f.startswith("checkpoint_step_"):
            continue
        try:
            step = int(f.rsplit("_", 1)[1])
        except ValueError:
            continue
        path = os.path.join(latest_run, f)
        out.append({
            "name": f"{name}_step_{step}",
            "path": path,
            "step": step,
            "modified": os.path.getmtime(path),
        })
    return sorted(out, key=lambda c: c["step"])


@app.route("/api/pipeline/activate-model", methods=["POST"])
def pipeline_activate_model():
    """
    Load the freshly-trained model into memory so the build view can chat with it
    (via the existing /api/generate SSE endpoint). The server may have booted
    model-less; this is what brings the model online for the first time.
    """
    global model
    ckpt = _latest_yougpt_checkpoint()
    if not ckpt:
        return jsonify({"error": "No trained checkpoint found yet."}), 400
    try:
        model = Model(checkpoint_path=ckpt)
    except Exception as e:  # noqa: BLE001 — surface the real reason to the UI
        return jsonify({"error": f"Could not load the trained model: {e}"}), 500
    return jsonify({"ready": True, "checkpoint": os.path.basename(ckpt)})


@app.route("/<path:path>")
def serve_static(path):
    return send_from_directory("static", path)


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description="Run MikeGPT")

    arguments.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Model checkpoint to load for chat/inference. Optional: without it the "
        "server boots model-less (onboarding + data dashboard work; chat is disabled).",
    )
    arguments.add_argument(
        "--admin-password",
        type=str,
        default=os.environ.get("ADMIN_PASSWORD"),
        help="Password for /admin dashboard (or set ADMIN_PASSWORD env var)",
    )
    arguments.add_argument(
        "--db",
        action="append",
        dest="databases",
        default=[],
        help="Path to a chat.db file for iMessage extraction (repeatable). "
        "Defaults to ~/Library/Messages/chat.db",
    )
    args = arguments.parse_args()

    if args.databases:
        DB_PATHS = [os.path.expanduser(db) for db in args.databases]
    else:
        DB_PATHS = [os.path.expanduser("~/Library/Messages/chat.db")]
    print(f"📂 iMessage database(s): {', '.join(DB_PATHS)}")

    ADMIN_PASSWORD = args.admin_password
    checkpoint_to_load = args.checkpoint or _latest_yougpt_checkpoint()
    if checkpoint_to_load:
        try:
            model = Model(checkpoint_path=checkpoint_to_load)
            print(f"🧠 Model loaded from {checkpoint_to_load}")
        except Exception as e:  # noqa: BLE001
            print(f"⚠️  Could not load {checkpoint_to_load}: {e}")
            print("🧠 Booting model-less — run the pipeline to train a checkpoint.")
    else:
        print(
            "🧠 No checkpoint found; booting model-less "
            "(onboarding + data dashboard work; chat is disabled)."
        )

    # Create static folder if it doesn't exist
    os.makedirs("static", exist_ok=True)
    # threaded=True so the training stream + control endpoints (stop) can be served
    # concurrently — a single-threaded server would block Stop behind the live stream.
    app.run(debug=False, port=5002, host="0.0.0.0", threaded=True)
