// coding=utf-8
//! The main BERT model implementation

use ndarray::{Array2, Array3};

use crate::activations::Activation;
use crate::config::BertConfig;
use crate::layers::{Dense, Dropout, Embedding, LayerNorm, TransformerLayer};

/// BERT model ("Bidirectional Embedding Representations from a Transformer").
///
/// # Example usage:
/// ```rust,no_run
/// use bert4rec_rs::{BertConfig, BertModel};
/// use ndarray::array;
///
/// let input_ids = array![[31, 51, 99], [15, 5, 0]];
/// let input_mask = Some(array![[1, 1, 1], [1, 1, 0]]);
///
/// let config = BertConfig {
///     vocab_size: 32000,
///     hidden_size: 512,
///     num_hidden_layers: 8,
///     num_attention_heads: 6,
///     intermediate_size: 1024,
///     ..Default::default()
/// };
///
/// let mut model = BertModel::new(config, true);
/// let sequence_output = model.forward(&input_ids, input_mask.as_ref(), None);
/// ```
#[derive(Debug)]
pub struct BertModel {
    config: BertConfig,
    is_training: bool,
    
    // Embeddings
    word_embeddings: Embedding,
    token_type_embeddings: Embedding,
    position_embeddings: Embedding,
    embeddings_layer_norm: LayerNorm,
    embeddings_dropout: Dropout,
    
    // Encoder layers
    encoder_layers: Vec<TransformerLayer>,
}

impl BertModel {
    /// Constructs a new BertModel.
    ///
    /// # Arguments
    /// * `config` - BertConfig instance
    /// * `is_training` - True for training model, false for eval model
    pub fn new(config: BertConfig, is_training: bool) -> Self {
        let hidden_dropout_prob = if is_training {
            config.hidden_dropout_prob
        } else {
            0.0
        };
        
        let attention_probs_dropout_prob = if is_training {
            config.attention_probs_dropout_prob
        } else {
            0.0
        };

        // Initialize embeddings
        let word_embeddings = Embedding::new(
            config.vocab_size,
            config.hidden_size,
            config.initializer_range,
        );
        
        let token_type_embeddings = Embedding::new(
            config.type_vocab_size,
            config.hidden_size,
            config.initializer_range,
        );
        
        let position_embeddings = Embedding::new(
            config.max_position_embeddings,
            config.hidden_size,
            config.initializer_range,
        );
        
        let embeddings_layer_norm = LayerNorm::new(config.hidden_size);
        let embeddings_dropout = Dropout::new(hidden_dropout_prob);

        // Initialize encoder layers
        let intermediate_act = Activation::from_str(&config.hidden_act);
        let encoder_layers: Vec<TransformerLayer> = (0..config.num_hidden_layers)
            .map(|_| {
                TransformerLayer::new(
                    config.hidden_size,
                    config.num_attention_heads,
                    config.intermediate_size,
                    intermediate_act,
                    hidden_dropout_prob,
                    attention_probs_dropout_prob,
                    config.initializer_range,
                )
            })
            .collect();

        Self {
            config,
            is_training,
            word_embeddings,
            token_type_embeddings,
            position_embeddings,
            embeddings_layer_norm,
            embeddings_dropout,
            encoder_layers,
        }
    }

    /// Set training mode
    pub fn train(&mut self) {
        self.is_training = true;
        self.embeddings_dropout = Dropout::new(self.config.hidden_dropout_prob);
        // In a full implementation, we'd update all dropout layers
    }

    /// Set evaluation mode
    pub fn eval(&mut self) {
        self.is_training = false;
        self.embeddings_dropout = Dropout::new(0.0);
        // In a full implementation, we'd update all dropout layers
    }

    /// Create attention mask from input mask
    /// 
    /// # Arguments
    /// * `input_ids` - [batch_size, seq_length]
    /// * `input_mask` - [batch_size, seq_length]
    /// 
    /// # Returns
    /// * attention_mask - [batch_size, seq_length, seq_length]
    fn create_attention_mask(
        &self,
        input_ids: &Array2<usize>,
        input_mask: &Array2<u8>,
    ) -> Array3<f32> {
        let batch_size = input_ids.shape()[0];
        let seq_length = input_ids.shape()[1];
        
        let mut attention_mask = Array3::zeros((batch_size, seq_length, seq_length));
        
        for b in 0..batch_size {
            for i in 0..seq_length {
                for j in 0..seq_length {
                    // We can attend to position j if input_mask[b, j] is 1
                    attention_mask[[b, i, j]] = input_mask[[b, j]] as f32;
                }
            }
        }
        
        attention_mask
    }

    /// Compute embeddings
    /// 
    /// # Arguments
    /// * `input_ids` - [batch_size, seq_length]
    /// * `token_type_ids` - [batch_size, seq_length] (optional)
    /// 
    /// # Returns
    /// * embeddings - [batch_size, seq_length, hidden_size]
    fn embedding_lookup(
        &self,
        input_ids: &Array2<usize>,
        token_type_ids: Option<&Array2<usize>>,
    ) -> Array3<f32> {
        let batch_size = input_ids.shape()[0];
        let seq_length = input_ids.shape()[1];
        
        // Word embeddings
        let word_embeds = self.word_embeddings.forward(input_ids);
        
        // Token type embeddings (default to zeros if not provided)
        let token_type_embeds = match token_type_ids {
            Some(ids) => self.token_type_embeddings.forward(ids),
            None => {
                let zero_ids = Array2::zeros((batch_size, seq_length));
                self.token_type_embeddings.forward(&zero_ids)
            }
        };
        
        // Position embeddings
        let position_ids = Array2::from_shape_fn((batch_size, seq_length), |(_, j)| j);
        let position_embeds = self.position_embeddings.forward(&position_ids);
        
        // Sum all embeddings
        let embeddings = &word_embeds + &token_type_embeds + &position_embeds;
        
        // Layer norm and dropout
        let embeddings = self.embeddings_layer_norm.forward_3d(&embeddings);
        self.embeddings_dropout.forward(&embeddings)
    }

    /// Reshape tensor to matrix (2D)
    fn reshape_to_matrix(&self, input: &Array3<f32>) -> Array2<f32> {
        let shape = input.shape();
        let batch_size = shape[0];
        let seq_length = shape[1];
        let hidden_size = shape[2];
        
        input.clone()
            .into_shape_with_order((batch_size * seq_length, hidden_size))
            .unwrap()
    }

    /// Reshape matrix back to 3D tensor
    fn reshape_from_matrix(&self, input: &Array2<f32>, batch_size: usize, seq_length: usize) -> Array3<f32> {
        let hidden_size = input.shape()[1];
        
        input.clone()
            .into_shape_with_order((batch_size, seq_length, hidden_size))
            .unwrap()
    }

    /// Forward pass through the BERT model
    /// 
    /// # Arguments
    /// * `input_ids` - int Tensor of shape [batch_size, seq_length]
    /// * `input_mask` - (optional) int Tensor of shape [batch_size, seq_length]
    /// * `token_type_ids` - (optional) int Tensor of shape [batch_size, seq_length]
    /// 
    /// # Returns
    /// * sequence_output - float Tensor of shape [batch_size, seq_length, hidden_size]
    pub fn forward(
        &self,
        input_ids: &Array2<usize>,
        input_mask: Option<&Array2<u8>>,
        token_type_ids: Option<&Array2<usize>>,
    ) -> Array3<f32> {
        let batch_size = input_ids.shape()[0];
        let seq_length = input_ids.shape()[1];

        // Create default input mask if not provided
        let default_mask = Array2::ones((batch_size, seq_length));
        let input_mask = input_mask.unwrap_or(&default_mask);

        // Compute embeddings
        let embedding_output = self.embedding_lookup(input_ids, token_type_ids);

        // Create attention mask
        let attention_mask = self.create_attention_mask(input_ids, input_mask);

        // Reshape to 2D for transformer layers
        let mut prev_output = self.reshape_to_matrix(&embedding_output);

        // Run through encoder layers
        for layer in &self.encoder_layers {
            prev_output = layer.forward(
                &prev_output,
                Some(&attention_mask),
                batch_size,
                seq_length,
            );
        }

        // Reshape back to 3D
        self.reshape_from_matrix(&prev_output, batch_size, seq_length)
    }

    /// Forward pass returning all encoder layer outputs
    pub fn forward_all_layers(
        &self,
        input_ids: &Array2<usize>,
        input_mask: Option<&Array2<u8>>,
        token_type_ids: Option<&Array2<usize>>,
    ) -> Vec<Array3<f32>> {
        let batch_size = input_ids.shape()[0];
        let seq_length = input_ids.shape()[1];

        let default_mask = Array2::ones((batch_size, seq_length));
        let input_mask = input_mask.unwrap_or(&default_mask);

        let embedding_output = self.embedding_lookup(input_ids, token_type_ids);
        let attention_mask = self.create_attention_mask(input_ids, input_mask);

        let mut prev_output = self.reshape_to_matrix(&embedding_output);
        let mut all_layer_outputs = Vec::with_capacity(self.encoder_layers.len());

        for layer in &self.encoder_layers {
            prev_output = layer.forward(
                &prev_output,
                Some(&attention_mask),
                batch_size,
                seq_length,
            );
            all_layer_outputs.push(self.reshape_from_matrix(&prev_output, batch_size, seq_length));
        }

        all_layer_outputs
    }

    /// Get the embedding table (for weight tying)
    pub fn get_embedding_table(&self) -> &Array2<f32> {
        &self.word_embeddings.weights
    }

    /// Get the config
    pub fn config(&self) -> &BertConfig {
        &self.config
    }
}

/// BERT4Rec specific model that adds a masked language model head
#[derive(Debug)]
pub struct Bert4Rec {
    bert: BertModel,
    output_bias: ndarray::Array1<f32>,
    output_dense: Dense,
    output_layer_norm: LayerNorm,
}

impl Bert4Rec {
    pub fn new(config: BertConfig, is_training: bool) -> Self {
        let vocab_size = config.vocab_size;
        let hidden_size = config.hidden_size;
        let initializer_range = config.initializer_range;
        
        let bert = BertModel::new(config, is_training);
        let output_bias = ndarray::Array1::zeros(vocab_size);
        let output_dense = Dense::new(hidden_size, hidden_size, Some(Activation::Gelu), initializer_range);
        let output_layer_norm = LayerNorm::new(hidden_size);

        Self {
            bert,
            output_bias,
            output_dense,
            output_layer_norm,
        }
    }

    /// Forward pass returning logits over vocabulary
    /// 
    /// # Arguments
    /// * `input_ids` - [batch_size, seq_length]
    /// * `input_mask` - [batch_size, seq_length] (optional)
    /// * `masked_positions` - [batch_size, num_masked] positions to predict
    /// 
    /// # Returns
    /// * logits - [batch_size * num_masked, vocab_size]
    pub fn forward(
        &self,
        input_ids: &Array2<usize>,
        input_mask: Option<&Array2<u8>>,
        masked_positions: &Array2<usize>,
    ) -> Array2<f32> {
        let sequence_output = self.bert.forward(input_ids, input_mask, None);
        
        let batch_size = input_ids.shape()[0];
        let num_masked = masked_positions.shape()[1];
        let hidden_size = self.bert.config().hidden_size;
        
        // Gather hidden states at masked positions
        let mut masked_hidden = Array2::zeros((batch_size * num_masked, hidden_size));
        
        for b in 0..batch_size {
            for m in 0..num_masked {
                let pos = masked_positions[[b, m]];
                for h in 0..hidden_size {
                    masked_hidden[[b * num_masked + m, h]] = sequence_output[[b, pos, h]];
                }
            }
        }
        
        // Transform
        let transformed = self.output_dense.forward(&masked_hidden);
        let transformed = self.output_layer_norm.forward_2d(&transformed);
        
        // Project to vocab: [batch * num_masked, hidden] x [hidden, vocab] + bias
        let embedding_table = self.bert.get_embedding_table();
        let logits = transformed.dot(&embedding_table.t()) + &self.output_bias;
        
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_bert_model_creation() {
        let config = BertConfig {
            vocab_size: 100,
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 128,
            max_position_embeddings: 32,
            ..Default::default()
        };
        
        let model = BertModel::new(config, false);
        assert_eq!(model.encoder_layers.len(), 2);
    }

    #[test]
    fn test_bert_forward() {
        let config = BertConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 64,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            ..Default::default()
        };
        
        let model = BertModel::new(config.clone(), false);
        
        let input_ids = array![[1, 2, 3, 4], [5, 6, 7, 8]];
        let input_mask = array![[1, 1, 1, 1], [1, 1, 1, 0]];
        
        let output = model.forward(&input_ids, Some(&input_mask), None);
        
        assert_eq!(output.shape(), &[2, 4, 32]);
    }

    #[test]
    fn test_bert4rec_forward() {
        let config = BertConfig {
            vocab_size: 100,
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 64,
            max_position_embeddings: 16,
            ..Default::default()
        };
        
        let model = Bert4Rec::new(config.clone(), false);
        
        let input_ids = array![[1, 2, 3, 4], [5, 6, 7, 8]];
        let masked_positions = array![[1, 2], [0, 3]];
        
        let logits = model.forward(&input_ids, None, &masked_positions);
        
        assert_eq!(logits.shape(), &[4, 100]); // batch_size * num_masked, vocab_size
    }
}
