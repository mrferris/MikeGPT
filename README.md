# MikeGPT
mikegpt.com
<p align="center">
  <img src="static/images/mikegpt-chat.png" alt="MikeGPT" width="700">
</p>

An effort to instill my taste in speaking (or lack of!) into sand. Pre-training a transformer model on nothing but every text I've sent in the past decade. 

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

## Data Dashboard

iMessage extraction is served by the main app. Pass a `chat.db` with `--db`
(defaults to `~/Library/Messages/chat.db`):

```bash
python app.py --checkpoint checkpoints/pretrained.pt --db ~/Library/Messages/chat.db
```

The data endpoints live under `/api/data/*` (`/api/data/conversations`,
`/api/data/conversation/<contact_id>`, `/api/data/generate-dataset`) and export
training data to `data/text_data/`.

## Train a Tokenizer

```bash
python tokenization.py data/text_data/imessages_dataset.txt \
  --vocab-size 8192 \
  --output-vocab vocab/mikegpt_vocab_8192.json \
  --output-merges vocab/mikegpt_merges_8192.pkl
```
