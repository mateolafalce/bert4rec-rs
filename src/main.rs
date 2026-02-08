// coding=utf-8
//! BERT4Rec-RS - BERT for Sequential Recommendations in Rust
//!
//! This is a Rust port of the BERT4Rec model originally implemented in TensorFlow/Python.
//! It provides a pure Rust implementation of the BERT transformer architecture
//! for sequential recommendation tasks.

use bert4rec_rs::{Bert4Rec, BertConfig, BertModel};
use ndarray::array;

fn main() {
    println!("=================================================");
    println!("  BERT4Rec-RS - BERT Transformer in Rust");
    println!("=================================================\n");

    // Example 1: Basic BERT model usage
    demo_bert_model();

    // Example 2: BERT4Rec for recommendations
    demo_bert4rec();

    // Example 3: Loading config from JSON (conceptual)
    demo_config();
}

/// Demonstrates basic BERT model usage
fn demo_bert_model() {
    println!("Demo 1: Basic BERT Model\n");

    // Create a small BERT configuration
    let config = BertConfig {
        vocab_size: 100,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        intermediate_size: 256,
        max_position_embeddings: 50,
        hidden_dropout_prob: 0.0,
        attention_probs_dropout_prob: 0.0,
        ..Default::default()
    };

    println!("Config: {} layers, {} heads, {} hidden size",
        config.num_hidden_layers,
        config.num_attention_heads,
        config.hidden_size
    );

    // Create model in evaluation mode
    let model = BertModel::new(config.clone(), false);

    // Example input: batch of 2 sequences, each with 5 tokens
    let input_ids = array![
        [1, 5, 10, 15, 20],
        [2, 6, 11, 16, 21]
    ];

    // Attention mask: 1 for real tokens, 0 for padding
    let input_mask = array![
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0]  // Last token is padding
    ];

    println!("Input shape: {:?}", input_ids.shape());
    println!("Running forward pass...");

    let output = model.forward(&input_ids, Some(&input_mask), None);

    println!("Output shape: {:?}", output.shape());
    println!("First token hidden state (first 8 dims): {:?}",
        &output.slice(ndarray::s![0, 0, 0..8]).to_vec()
    );
    println!();
}

/// Demonstrates BERT4Rec for recommendations
fn demo_bert4rec() {
    println!("Demo 2: BERT4Rec for Recommendations\n");

    // Configuration for a recommendation model
    // vocab_size = number of items in catalog
    let config = BertConfig {
        vocab_size: 1000,  // 1000 items in catalog
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        intermediate_size: 256,
        max_position_embeddings: 50,
        hidden_dropout_prob: 0.0,
        attention_probs_dropout_prob: 0.0,
        ..Default::default()
    };

    let model = Bert4Rec::new(config, false);

    // User interaction history (item IDs)
    // 0 is typically used as mask token for items to predict
    let user_history = array![
        [101, 205, 333, 0, 0],   // User 1: watched items 101, 205, 333, predict next 2
        [50, 75, 100, 125, 0]    // User 2: watched 4 items, predict last
    ];

    // Positions to predict (where we have mask tokens)
    let masked_positions = array![
        [3, 4],  // Predict positions 3 and 4 for user 1
        [4, 4]   // Predict position 4 for user 2 (duplicate for shape consistency)
    ];

    println!("User history shape: {:?}", user_history.shape());
    println!("Predicting at positions: {:?}", masked_positions);

    let logits = model.forward(&user_history, None, &masked_positions);

    println!("Logits shape: {:?}", logits.shape());
    
    // Get top-5 recommendations for first masked position
    let first_logits = logits.row(0);
    let mut items_with_scores: Vec<(usize, f32)> = first_logits
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, s))
        .collect();
    items_with_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("\nTop 5 item recommendations for User 1, Position 3:");
    for (rank, (item_id, score)) in items_with_scores.iter().take(5).enumerate() {
        println!("  {}. Item {} (score: {:.4})", rank + 1, item_id, score);
    }
    println!();
}

/// Demonstrates configuration handling
fn demo_config() {
    println!("Demo 3: Configuration Handling\n");

    // Create config with builder pattern
    let config = BertConfig {
        vocab_size: 30522,
        hidden_size: 768,
        num_hidden_layers: 12,
        num_attention_heads: 12,
        intermediate_size: 3072,
        hidden_act: "gelu".to_string(),
        hidden_dropout_prob: 0.1,
        attention_probs_dropout_prob: 0.1,
        max_position_embeddings: 512,
        type_vocab_size: 2,
        initializer_range: 0.02,
    };

    println!("BERT-base configuration:");
    println!("{}", config.to_json_string());

    // Attention head size
    println!("Attention head size: {} (hidden_size / num_heads)",
        config.attention_head_size()
    );

    println!("\nAll demos completed successfully!");
}
