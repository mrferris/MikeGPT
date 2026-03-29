# MikeGPT
mikegpt.com
<p align="center">
  <img src="static/images/mikegpt-chat.png" alt="MikeGPT" width="700">
</p>

An uphill effort to instill my taste in speaking into sand. Pre-training a transformer model on nothing but every text I've sent in the past decade. 

# Overview 

MikeGPT is created via a pipeline:

**Data Dashboard**



## Setup

```bash
# Clone with the artisinal-lm dependency as a sibling
git clone https://github.com/mrferris/mikegpt.git
git clone https://github.com/mrferris/artisinal-lm.git

cd mikegpt
pip install -r requirements.txt
```

## Run

```bash
python app.py --checkpoint checkpoints/pretrained.pt --admin-password yourpassword
```

- **Chat UI**: [http://localhost:5002](http://localhost:5002)
- **MikeRL** (token tree explorer): [http://localhost:5002/mike-rl](http://localhost:5002/mike-rl)
- **Monitoring dashboard**: [http://localhost:5002/admin](http://localhost:5002/admin)

## MikeRL

<p align="center">
  <img src="static/images/mikerl.gif" alt="MikeRL" width="700">
</p>

MikeRL is an interactive token tree explorer for reinforcement learning. Navigate the model's probability distribution over next tokens, select good and bad generation paths, and run GRPO training steps to align the model in real time.

**Pair mode**: Explore the token tree, mark a good path and a bad path, and train. Fine-grained control over individual token sequences.

**Group mode**: Generate 8 diverse responses, rank them, and train. Broader learning signal across many outputs at once.

## Messages access & privacy

Everything runs locally — your messages never leave your machine.

macOS protects `~/Library/Messages`, so a fresh terminal usually can't read `chat.db` directly. Instead of asking for Full Disk Access, the app asks Finder (which can always read it) to copy the database into `data/imessage_snapshot/`. That triggers a single inline **"Terminal would like to control Finder"** dialog — one click, takes effect immediately, no settings pane, no terminal relaunch. The permission is scoped: it's "this terminal can tell Finder to do things," not blanket disk access. The snapshot is opened read-only and deleted automatically when training finishes.

If you'd rather have zero dialogs across repeated runs, granting your terminal Full Disk Access in System Settings → Privacy & Security works too (that route requires relaunching the terminal once).

## Data Dashboard

Extract and curate iMessage training data:

```bash
python data_dashboard.py --db ~/Library/Messages/chat.db
```

Open [http://localhost:5001](http://localhost:5001) to browse conversations, select training data, and export to `data/text_data/`.

## Train a Tokenizer

```bash
python tokenization.py data/text_data/imessages_dataset.txt \
  --vocab-size 8192 \
  --output-vocab vocab/mikegpt_vocab_8192.json \
  --output-merges vocab/mikegpt_merges_8192.pkl
```
