// coding=utf-8
//! Configuration for BertModel

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Configuration for `BertModel`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BertConfig {
    /// Vocabulary size of `input_ids` in `BertModel`.
    pub vocab_size: usize,
    
    /// Size of the encoder layers and the pooler layer.
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    
    /// Number of hidden layers in the Transformer encoder.
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    
    /// Number of attention heads for each attention layer in the Transformer encoder.
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    
    /// The size of the "intermediate" (i.e., feed-forward) layer in the Transformer encoder.
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    
    /// The non-linear activation function in the encoder and pooler.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    
    /// The dropout probability for all fully connected layers in the embeddings, encoder, and pooler.
    #[serde(default = "default_hidden_dropout_prob")]
    pub hidden_dropout_prob: f32,
    
    /// The dropout ratio for the attention probabilities.
    #[serde(default = "default_attention_probs_dropout_prob")]
    pub attention_probs_dropout_prob: f32,
    
    /// The maximum sequence length that this model might ever be used with.
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    
    /// The vocabulary size of the `token_type_ids` passed into `BertModel`.
    #[serde(default = "default_type_vocab_size")]
    pub type_vocab_size: usize,
    
    /// The stdev of the truncated_normal_initializer for initializing all weight matrices.
    #[serde(default = "default_initializer_range")]
    pub initializer_range: f32,
}

fn default_hidden_size() -> usize { 768 }
fn default_num_hidden_layers() -> usize { 12 }
fn default_num_attention_heads() -> usize { 12 }
fn default_intermediate_size() -> usize { 3072 }
fn default_hidden_act() -> String { "gelu".to_string() }
fn default_hidden_dropout_prob() -> f32 { 0.1 }
fn default_attention_probs_dropout_prob() -> f32 { 0.1 }
fn default_max_position_embeddings() -> usize { 512 }
fn default_type_vocab_size() -> usize { 16 }
fn default_initializer_range() -> f32 { 0.02 }

impl BertConfig {
    /// Constructs a new BertConfig with the given vocabulary size and default values.
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            hidden_size: default_hidden_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            intermediate_size: default_intermediate_size(),
            hidden_act: default_hidden_act(),
            hidden_dropout_prob: default_hidden_dropout_prob(),
            attention_probs_dropout_prob: default_attention_probs_dropout_prob(),
            max_position_embeddings: default_max_position_embeddings(),
            type_vocab_size: default_type_vocab_size(),
            initializer_range: default_initializer_range(),
        }
    }

    /// Constructs a `BertConfig` from a json file of parameters.
    pub fn from_json_file<P: AsRef<Path>>(json_file: P) -> Result<Self, std::io::Error> {
        let file = File::open(json_file)?;
        let reader = BufReader::new(file);
        let config: BertConfig = serde_json::from_reader(reader)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(config)
    }

    /// Serializes this instance to a JSON string.
    pub fn to_json_string(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }

    /// Get the size per attention head
    pub fn attention_head_size(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

impl Default for BertConfig {
    fn default() -> Self {
        Self::new(30522) // BERT base vocabulary size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_creation() {
        let config = BertConfig::new(1000);
        assert_eq!(config.vocab_size, 1000);
        assert_eq!(config.hidden_size, 768);
        assert_eq!(config.num_hidden_layers, 12);
    }

    #[test]
    fn test_config_serialization() {
        let config = BertConfig::new(1000);
        let json = config.to_json_string();
        assert!(json.contains("\"vocab_size\": 1000"));
    }
}
