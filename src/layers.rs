// coding=utf-8
//! Neural network layers for BERT

use ndarray::{Array1, Array2, Array3, Array4, Axis};
use rand::Rng;
use rand_distr::{Distribution, Normal};

use crate::activations::{softmax_4d_last_axis, Activation};

/// Dense (fully connected) layer
#[derive(Debug, Clone)]
pub struct Dense {
    pub weights: Array2<f32>,
    pub bias: Array1<f32>,
    pub activation: Option<Activation>,
}

impl Dense {
    /// Create a new dense layer with random initialization
    pub fn new(
        input_size: usize,
        output_size: usize,
        activation: Option<Activation>,
        initializer_range: f32,
    ) -> Self {
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, initializer_range).unwrap();
        
        let weights = Array2::from_shape_fn((input_size, output_size), |_| {
            normal.sample(&mut rng)
        });
        
        let bias = Array1::zeros(output_size);
        
        Self {
            weights,
            bias,
            activation,
        }
    }

    /// Forward pass for dense layer
    /// Input shape: [batch_size * seq_length, input_size]
    /// Output shape: [batch_size * seq_length, output_size]
    pub fn forward(&self, input: &Array2<f32>) -> Array2<f32> {
        let output = input.dot(&self.weights) + &self.bias;
        
        match &self.activation {
            Some(act) => act.apply(&output),
            None => output,
        }
    }
}

/// Layer Normalization
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub gamma: Array1<f32>, // scale
    pub beta: Array1<f32>,  // shift
    pub epsilon: f32,
}

impl LayerNorm {
    pub fn new(hidden_size: usize) -> Self {
        Self {
            gamma: Array1::ones(hidden_size),
            beta: Array1::zeros(hidden_size),
            epsilon: 1e-12,
        }
    }

    /// Apply layer normalization
    /// Input: [batch_size, seq_length, hidden_size] or [batch_size * seq_length, hidden_size]
    pub fn forward_2d(&self, input: &Array2<f32>) -> Array2<f32> {
        let mean = input.mean_axis(Axis(1)).unwrap();
        let variance = input.var_axis(Axis(1), 0.0);
        
        let std_dev = (&variance + self.epsilon).mapv(|x| x.sqrt());
        
        let normalized = (input - &mean.insert_axis(Axis(1))) / &std_dev.insert_axis(Axis(1));
        
        &normalized * &self.gamma + &self.beta
    }
    
    pub fn forward_3d(&self, input: &Array3<f32>) -> Array3<f32> {
        let shape = input.shape();
        let batch_seq = shape[0] * shape[1];
        let hidden_size = shape[2];
        
        // Reshape to 2D
        let input_2d = input.clone().into_shape_with_order((batch_seq, hidden_size)).unwrap();
        
        // Apply layer norm
        let output_2d = self.forward_2d(&input_2d);
        
        // Reshape back to 3D
        output_2d.into_shape_with_order((shape[0], shape[1], hidden_size)).unwrap()
    }
}

/// Dropout layer
#[derive(Debug, Clone)]
pub struct Dropout {
    pub dropout_prob: f32,
    pub training: bool,
}

impl Dropout {
    pub fn new(dropout_prob: f32) -> Self {
        Self {
            dropout_prob,
            training: true,
        }
    }

    pub fn forward<D: ndarray::Dimension>(&self, input: &ndarray::Array<f32, D>) -> ndarray::Array<f32, D> {
        if !self.training || self.dropout_prob == 0.0 {
            return input.clone();
        }

        let mut rng = rand::thread_rng();
        let scale = 1.0 / (1.0 - self.dropout_prob);
        
        input.mapv(|x| {
            if rng.gen::<f32>() < self.dropout_prob {
                0.0
            } else {
                x * scale
            }
        })
    }
}

/// Embedding lookup table
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weights: Array2<f32>,
}

impl Embedding {
    pub fn new(vocab_size: usize, embedding_size: usize, initializer_range: f32) -> Self {
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, initializer_range).unwrap();
        
        let weights = Array2::from_shape_fn((vocab_size, embedding_size), |_| {
            normal.sample(&mut rng)
        });
        
        Self { weights }
    }

    /// Lookup embeddings for given ids
    /// Input: [batch_size, seq_length]
    /// Output: [batch_size, seq_length, embedding_size]
    pub fn forward(&self, input_ids: &Array2<usize>) -> Array3<f32> {
        let (batch_size, seq_length) = (input_ids.shape()[0], input_ids.shape()[1]);
        let embedding_size = self.weights.shape()[1];
        
        let mut output = Array3::zeros((batch_size, seq_length, embedding_size));
        
        for b in 0..batch_size {
            for s in 0..seq_length {
                let id = input_ids[[b, s]];
                for e in 0..embedding_size {
                    output[[b, s, e]] = self.weights[[id, e]];
                }
            }
        }
        
        output
    }
}

/// Multi-Head Attention Layer
#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    pub query: Dense,
    pub key: Dense,
    pub value: Dense,
    pub num_attention_heads: usize,
    pub size_per_head: usize,
    pub dropout: Dropout,
}

impl MultiHeadAttention {
    pub fn new(
        hidden_size: usize,
        num_attention_heads: usize,
        attention_probs_dropout_prob: f32,
        initializer_range: f32,
    ) -> Self {
        let size_per_head = hidden_size / num_attention_heads;
        let all_head_size = num_attention_heads * size_per_head;

        Self {
            query: Dense::new(hidden_size, all_head_size, None, initializer_range),
            key: Dense::new(hidden_size, all_head_size, None, initializer_range),
            value: Dense::new(hidden_size, all_head_size, None, initializer_range),
            num_attention_heads,
            size_per_head,
            dropout: Dropout::new(attention_probs_dropout_prob),
        }
    }

    /// Transpose for attention scores
    /// [batch_size, seq_length, num_heads * size_per_head] -> [batch_size, num_heads, seq_length, size_per_head]
    fn transpose_for_scores(&self, x: &Array2<f32>, batch_size: usize, seq_length: usize) -> Array4<f32> {
        let reshaped = x.clone()
            .into_shape_with_order((batch_size, seq_length, self.num_attention_heads, self.size_per_head))
            .unwrap();
        
        // Transpose from [B, S, N, H] to [B, N, S, H]
        reshaped.permuted_axes([0, 2, 1, 3])
    }

    /// Forward pass
    /// from_tensor, to_tensor: [batch_size * seq_length, hidden_size]
    /// attention_mask: [batch_size, from_seq_length, to_seq_length]
    pub fn forward(
        &self,
        from_tensor: &Array2<f32>,
        to_tensor: &Array2<f32>,
        attention_mask: Option<&Array3<f32>>,
        batch_size: usize,
        from_seq_length: usize,
        to_seq_length: usize,
    ) -> Array2<f32> {
        // Compute Q, K, V projections
        let query_layer = self.query.forward(from_tensor);
        let key_layer = self.key.forward(to_tensor);
        let value_layer = self.value.forward(to_tensor);

        // Reshape and transpose for multi-head attention
        // [B*F, N*H] -> [B, N, F, H]
        let query_layer = self.transpose_for_scores(&query_layer, batch_size, from_seq_length);
        let key_layer = self.transpose_for_scores(&key_layer, batch_size, to_seq_length);

        // Compute attention scores: [B, N, F, H] x [B, N, H, T] -> [B, N, F, T]
        let mut attention_scores = Array4::zeros((batch_size, self.num_attention_heads, from_seq_length, to_seq_length));
        
        for b in 0..batch_size {
            for n in 0..self.num_attention_heads {
                for f in 0..from_seq_length {
                    for t in 0..to_seq_length {
                        let mut score = 0.0_f32;
                        for h in 0..self.size_per_head {
                            score += query_layer[[b, n, f, h]] * key_layer[[b, n, t, h]];
                        }
                        attention_scores[[b, n, f, t]] = score;
                    }
                }
            }
        }

        // Scale attention scores
        let scale = 1.0 / (self.size_per_head as f32).sqrt();
        attention_scores *= scale;

        // Apply attention mask
        if let Some(mask) = attention_mask {
            // mask shape: [B, F, T] -> expand to [B, 1, F, T]
            for b in 0..batch_size {
                for n in 0..self.num_attention_heads {
                    for f in 0..from_seq_length {
                        for t in 0..to_seq_length {
                            if mask[[b, f, t]] == 0.0 {
                                attention_scores[[b, n, f, t]] += -10000.0;
                            }
                        }
                    }
                }
            }
        }

        // Softmax
        let attention_probs = softmax_4d_last_axis(&attention_scores);
        
        // Apply dropout
        let attention_probs = self.dropout.forward(&attention_probs);

        // Reshape value layer
        let value_layer = value_layer
            .into_shape_with_order((batch_size, to_seq_length, self.num_attention_heads, self.size_per_head))
            .unwrap()
            .permuted_axes([0, 2, 1, 3]);

        // Compute context: [B, N, F, T] x [B, N, T, H] -> [B, N, F, H]
        let mut context_layer = Array4::zeros((batch_size, self.num_attention_heads, from_seq_length, self.size_per_head));
        
        for b in 0..batch_size {
            for n in 0..self.num_attention_heads {
                for f in 0..from_seq_length {
                    for h in 0..self.size_per_head {
                        let mut ctx = 0.0_f32;
                        for t in 0..to_seq_length {
                            ctx += attention_probs[[b, n, f, t]] * value_layer[[b, n, t, h]];
                        }
                        context_layer[[b, n, f, h]] = ctx;
                    }
                }
            }
        }

        // Transpose back and reshape: [B, N, F, H] -> [B, F, N, H] -> [B*F, N*H]
        let context_layer = context_layer.permuted_axes([0, 2, 1, 3]);
        context_layer
            .into_shape_with_order((batch_size * from_seq_length, self.num_attention_heads * self.size_per_head))
            .unwrap()
    }
}

/// Transformer Layer (one block)
#[derive(Debug, Clone)]
pub struct TransformerLayer {
    pub attention: MultiHeadAttention,
    pub attention_output: Dense,
    pub attention_layer_norm: LayerNorm,
    pub intermediate: Dense,
    pub output: Dense,
    pub output_layer_norm: LayerNorm,
    pub dropout: Dropout,
}

impl TransformerLayer {
    pub fn new(
        hidden_size: usize,
        num_attention_heads: usize,
        intermediate_size: usize,
        intermediate_act: Activation,
        hidden_dropout_prob: f32,
        attention_probs_dropout_prob: f32,
        initializer_range: f32,
    ) -> Self {
        Self {
            attention: MultiHeadAttention::new(
                hidden_size,
                num_attention_heads,
                attention_probs_dropout_prob,
                initializer_range,
            ),
            attention_output: Dense::new(hidden_size, hidden_size, None, initializer_range),
            attention_layer_norm: LayerNorm::new(hidden_size),
            intermediate: Dense::new(hidden_size, intermediate_size, Some(intermediate_act), initializer_range),
            output: Dense::new(intermediate_size, hidden_size, None, initializer_range),
            output_layer_norm: LayerNorm::new(hidden_size),
            dropout: Dropout::new(hidden_dropout_prob),
        }
    }

    /// Forward pass through one transformer layer
    /// Input: [batch_size * seq_length, hidden_size]
    /// Returns: [batch_size * seq_length, hidden_size]
    pub fn forward(
        &self,
        input: &Array2<f32>,
        attention_mask: Option<&Array3<f32>>,
        batch_size: usize,
        seq_length: usize,
    ) -> Array2<f32> {
        // Self-attention
        let attention_output = self.attention.forward(
            input,
            input,
            attention_mask,
            batch_size,
            seq_length,
            seq_length,
        );

        // Linear projection + dropout + residual + layer norm
        let attention_output = self.attention_output.forward(&attention_output);
        let attention_output = self.dropout.forward(&attention_output);
        let attention_output = self.attention_layer_norm.forward_2d(&(attention_output + input));

        // Feed-forward network
        let intermediate_output = self.intermediate.forward(&attention_output);
        let layer_output = self.output.forward(&intermediate_output);
        let layer_output = self.dropout.forward(&layer_output);
        let layer_output = self.output_layer_norm.forward_2d(&(layer_output + &attention_output));

        layer_output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dense_layer() {
        let dense = Dense::new(4, 3, Some(Activation::Relu), 0.02);
        let input = Array2::ones((2, 4));
        let output = dense.forward(&input);
        assert_eq!(output.shape(), &[2, 3]);
    }

    #[test]
    fn test_layer_norm() {
        let ln = LayerNorm::new(4);
        let input = Array2::from_shape_fn((2, 4), |(i, j)| (i + j) as f32);
        let output = ln.forward_2d(&input);
        assert_eq!(output.shape(), &[2, 4]);
    }

    #[test]
    fn test_embedding() {
        let emb = Embedding::new(100, 8, 0.02);
        let input_ids = array![[0, 1, 2], [3, 4, 5]];
        let output = emb.forward(&input_ids);
        assert_eq!(output.shape(), &[2, 3, 8]);
    }
}
