# BERT4Rec-rs

A pure Rust implementation of BERT for Sequential Recommendations.

## Overview

This crate provides a Rust port of the BERT4Rec model, originally implemented in TensorFlow/Python by [FeiSun](https://github.com/FeiSun/BERT4Rec). BERT4Rec uses the BERT (Bidirectional Encoder Representations from Transformers) architecture to model user behavior sequences for recommendation tasks.

### Key Features

- **Pure Rust implementation** - No Python or TensorFlow dependencies
- **BERT Transformer architecture** - Multi-head self-attention, position embeddings, layer normalization
- **Optimized for recommendations** - Masked item prediction for sequential recommendation
- **Configurable** - Easy to adjust model size, number of layers, attention heads, etc.

## Architecture

The implementation includes:

| Component | Description |
|-----------|-------------|
| `BertConfig` | Model configuration (vocab size, hidden size, layers, etc.) |
| `BertModel` | Core BERT transformer encoder |
| `Bert4Rec` | BERT4Rec model with masked language model head |
| `MultiHeadAttention` | Scaled dot-product multi-head attention |
| `TransformerLayer` | Single transformer block (attention + FFN) |

## Usage

```rust
use bert4rec_rs::{Bert4Rec, BertConfig};
use ndarray::array;

// Create configuration
let config = BertConfig {
    vocab_size: 1000,      // Number of items in catalog
    hidden_size: 64,
    num_hidden_layers: 2,
    num_attention_heads: 2,
    intermediate_size: 256,
    ..Default::default()
};

// Create model
let model = Bert4Rec::new(config, false);

// User interaction history (item IDs, 0 = mask token)
let user_history = array![[101, 205, 333, 0]];
let masked_positions = array![[3]];  // Position to predict

// Get recommendations
let logits = model.forward(&user_history, None, &masked_positions);
```

## Building

```bash
cd bert4rec-rs
cargo build --release
```

## Running the Demo

```bash
cargo run
```

## Credits

This project is a Rust port of:

**BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer**

- **Original Implementation**: [FeiSun/BERT4Rec](https://github.com/FeiSun/BERT4Rec)
- **Paper**: [BERT4Rec: Sequential Recommendation with BERT](https://arxiv.org/abs/1904.06690) (Sun et al., CIKM 2019)

```bibtex
@inproceedings{sun2019bert4rec,
  title={BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer},
  author={Sun, Fei and Liu, Jun and Wu, Jian and Pei, Changhua and Lin, Xiao and Ou, Wenwu and Jiang, Peng},
  booktitle={Proceedings of the 28th ACM International Conference on Information and Knowledge Management},
  pages={1441--1450},
  year={2019}
}
```