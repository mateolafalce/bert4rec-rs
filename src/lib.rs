// coding=utf-8
//! # BERT4Rec-RS
//!
//! A Rust implementation of BERT for Sequential Recommendations.
//!
//! This crate provides a pure Rust implementation of the BERT transformer architecture,
//! specifically tailored for the BERT4Rec recommendation model.
//!
//! ## Example
//!
//! ```rust
//! use bert4rec_rs::{BertConfig, BertModel, Bert4Rec};
//! use ndarray::array;
//!
//! // Create configuration
//! let config = BertConfig {
//!     vocab_size: 1000,  // Number of items
//!     hidden_size: 64,
//!     num_hidden_layers: 2,
//!     num_attention_heads: 2,
//!     intermediate_size: 256,
//!     ..Default::default()
//! };
//!
//! // Create model
//! let model = Bert4Rec::new(config, false);
//!
//! // Run inference
//! let input_ids = array![[1, 2, 3, 0, 0]];  // Item sequence with mask token (0)
//! let masked_positions = array![[3]];        // Position to predict
//!
//! let logits = model.forward(&input_ids, None, &masked_positions);
//! ```

pub mod activations;
pub mod config;
pub mod layers;
pub mod model;

pub use config::BertConfig;
pub use model::{Bert4Rec, BertModel};
pub use activations::Activation;
