// coding=utf-8
//! Activation functions for BERT

use ndarray::{Array, Dimension};

/// Gaussian Error Linear Unit (GELU) activation function.
/// 
/// This is a smoother version of the RELU.
/// Original paper: https://arxiv.org/abs/1606.08415
pub fn gelu<D: Dimension>(input: &Array<f32, D>) -> Array<f32, D> {
    input.mapv(|x| {
        let cdf = 0.5 * (1.0 + erf(x / std::f32::consts::SQRT_2));
        x * cdf
    })
}

/// Error function approximation
fn erf(x: f32) -> f32 {
    // Horner's method approximation for erf
    let a1 = 0.254829592_f32;
    let a2 = -0.284496736_f32;
    let a3 = 1.421413741_f32;
    let a4 = -1.453152027_f32;
    let a5 = 1.061405429_f32;
    let p = 0.3275911_f32;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();

    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();

    sign * y
}

/// ReLU activation function
pub fn relu<D: Dimension>(input: &Array<f32, D>) -> Array<f32, D> {
    input.mapv(|x| x.max(0.0))
}

/// Tanh activation function
pub fn tanh<D: Dimension>(input: &Array<f32, D>) -> Array<f32, D> {
    input.mapv(|x| x.tanh())
}

/// Softmax activation function over the last dimension
pub fn softmax_2d(input: &ndarray::Array2<f32>) -> ndarray::Array2<f32> {
    let max_vals = input.fold_axis(ndarray::Axis(1), f32::NEG_INFINITY, |acc, &x| acc.max(x));
    let shifted = input - &max_vals.insert_axis(ndarray::Axis(1));
    let exp = shifted.mapv(|x| x.exp());
    let sum = exp.sum_axis(ndarray::Axis(1));
    &exp / &sum.insert_axis(ndarray::Axis(1))
}

/// Softmax over the last axis for 4D tensors (batch, heads, seq, seq)
pub fn softmax_4d_last_axis(input: &ndarray::Array4<f32>) -> ndarray::Array4<f32> {
    let shape = input.shape();
    let (b, h, m, n) = (shape[0], shape[1], shape[2], shape[3]);
    
    let mut output = ndarray::Array4::zeros((b, h, m, n));
    
    for bi in 0..b {
        for hi in 0..h {
            for mi in 0..m {
                // Get max for numerical stability
                let max_val = (0..n)
                    .map(|ni| input[[bi, hi, mi, ni]])
                    .fold(f32::NEG_INFINITY, f32::max);
                
                // Compute exp and sum
                let mut sum = 0.0_f32;
                for ni in 0..n {
                    let exp_val = (input[[bi, hi, mi, ni]] - max_val).exp();
                    output[[bi, hi, mi, ni]] = exp_val;
                    sum += exp_val;
                }
                
                // Normalize
                for ni in 0..n {
                    output[[bi, hi, mi, ni]] /= sum;
                }
            }
        }
    }
    
    output
}

/// Enum for activation functions
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    Gelu,
    Relu,
    Tanh,
    Linear,
}

impl Activation {
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "gelu" => Activation::Gelu,
            "relu" => Activation::Relu,
            "tanh" => Activation::Tanh,
            "linear" | "" => Activation::Linear,
            _ => panic!("Unsupported activation: {}", s),
        }
    }

    pub fn apply<D: Dimension>(&self, input: &Array<f32, D>) -> Array<f32, D> {
        match self {
            Activation::Gelu => gelu(input),
            Activation::Relu => relu(input),
            Activation::Tanh => tanh(input),
            Activation::Linear => input.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_gelu() {
        let input = array![[-1.0, 0.0, 1.0]];
        let output = gelu(&input);
        // GELU(0) = 0, GELU(1) ≈ 0.8413
        assert!((output[[0, 1]] - 0.0).abs() < 1e-4);
        assert!((output[[0, 2]] - 0.8413).abs() < 0.01);
    }

    #[test]
    fn test_relu() {
        let input = array![[-1.0, 0.0, 1.0]];
        let output = relu(&input);
        assert_eq!(output[[0, 0]], 0.0);
        assert_eq!(output[[0, 1]], 0.0);
        assert_eq!(output[[0, 2]], 1.0);
    }

    #[test]
    fn test_softmax() {
        let input = array![[1.0, 2.0, 3.0]];
        let output = softmax_2d(&input);
        let sum: f32 = output.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }
}
