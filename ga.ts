import { Activation, Layer, Network, Neuron, activation_names } from './nn'
import { random_1, random_element, random_normal } from './random'

export type Gene = {
  network: Network
  mutation_rate: number
}

export function random_gene(spec: {
  input_size: number
  output_size: number
}): Gene {
  return {
    network: {
      input_size: spec.input_size,
      output_size: spec.output_size,
      layers: [random_layer(spec.input_size, spec.output_size)],
    },
    mutation_rate: 0.5,
  }
}

function random_layer(n_in: number, n_out: number): Layer {
  let neurons: Neuron[] = []
  for (let i = 0; i < n_out; i++) {
    let activation = random_element(activation_names)
    let weights: number[] = []
    for (let i = 0; i < n_out; i++) {
      weights[i] = random_weight(activation, n_in, n_out)
    }
    neurons[i] = {
      bias: 0,
      weights,
      activation,
    }
  }
  return neurons
}

let { sqrt } = Math

function random_weight(
  activation: Activation,
  n_in: number,
  n_out: number,
): number {
  switch (activation) {
    case 'sigmoid':
    case 'tanh':
      // Xavier/Glorot Initialization
      return random_1() * sqrt(6 / (n_in + n_out))
    case 'relu':
    case 'gelu':
    case 'elu':
      // He Initialization
      return random_normal(0, sqrt(2 / n_in))
    default:
      return random_1()
  }
}
