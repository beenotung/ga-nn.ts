import { Activation, Layer, Network, Neuron, activation_names } from './nn'
import { random_1, random_element, random_normal, shuffle } from './random'

let { random, sqrt } = Math

export type Gene = {
  network: Network

  /* gene mutation rate */

  mutate_parameter_rate: number

  /* neuron mutation rate */

  initial_mutate_parameter_rate: number

  initial_mutate_bias_rate: number
  initial_mutate_bias_amount: number

  initial_mutate_weight_rate: number
  initial_mutate_weight_amount: number

  initial_mutate_activation_rate: number
}

export function random_gene(spec: {
  input_size: number
  output_size: number
}): Gene {
  let gene: Gene = {
    network: {
      input_size: spec.input_size,
      output_size: spec.output_size,
      layers: [],
    },

    /* gene mutation rate */

    mutate_parameter_rate: 1,

    /* neuron mutation rate */

    initial_mutate_parameter_rate: 1,

    initial_mutate_bias_rate: 1,
    initial_mutate_bias_amount: 1,

    initial_mutate_weight_rate: 1,
    initial_mutate_weight_amount: 1,

    initial_mutate_activation_rate: 1,
  }
  gene.network.layers.push(
    random_layer(gene, spec.input_size, spec.output_size),
  )
  return gene
}

function random_layer(gene: Gene, n_in: number, n_out: number): Layer {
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

      mutate_parameter_rate: gene.initial_mutate_parameter_rate,

      mutate_bias_rate: gene.initial_mutate_bias_rate,
      mutate_bias_amount: gene.initial_mutate_bias_amount,

      mutate_weight_rate: gene.initial_mutate_weight_rate,
      mutate_weight_amount: gene.initial_mutate_weight_amount,

      mutate_activation_rate: gene.initial_mutate_activation_rate,
    }
  }
  return neurons
}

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

export type PoolOption = {
  population_size: number
  input_size: number
  output_size: number
  task_type: 'classification' | 'regression'
}

export type Pool = {
  genes: Gene[]
  task_type: 'classification' | 'regression'
}

export function create_pool(options: PoolOption): Pool {
  let n = options.population_size
  let genes: Gene[] = new Array(n)
  for (let i = 0; i < n; i++) {
    genes[i] = random_gene(options)
  }
  return {
    task_type: options.task_type,
    genes,
  }
}

export type TrainingOptions =
  | {
      x: number[][]
      y: number[][]
    }
  | {
      compete(a: Network, b: Network): -1 | 0 | 1
    }
  | {
      evaluate(network: Network): number
    }

export function evolve_pool(pool: Pool, training: TrainingOptions) {
  // 1. evaluate
  // 2. select
  // 3. crossover
  // 4. mutate
}

/**
 * TODO handle case when architecture are different
 * @param a {Gene} a parent
 * @param b {Gene} b parent
 * @param c {Gene} child
 */
function crossover(a: Gene, b: Gene, c: Gene) {
  let a_layers = a.network.layers
  let b_layers = b.network.layers
  let c_layers = c.network.layers

  let L = a_layers.length
  for (let l = 0; l < L; l++) {
    let a_layer = a_layers[l]
    let b_layer = b_layers[l]
    let c_layer = c_layers[l]

    let n = a_layer.length
    for (let i = 0; i < n; i++) {
      let a_neuron = a_layer[i]
      let b_neuron = b_layer[i]
      let c_neuron = c_layer[i]

      let r = random()

      c_neuron.bias = a_neuron.bias * r + b_neuron.bias * (1 - r)
      c_neuron.activation =
        random() < 0.5 ? a_neuron.activation : b_neuron.activation

      let a_weights = a_neuron.weights
      let b_weights = b_neuron.weights
      let c_weights = c_neuron.weights

      let W = a_weights.length
      for (let w = 0; w < W; w++) {
        r = random()
        c_weights[w] = a_weights[w] * r + b_weights[w] * (1 - r)
      }
    }
  }
}

function mutate(input: Gene, output: Gene) {
  output.mutate_parameter_rate =
    random() < input.mutate_parameter_rate
      ? input.mutate_parameter_rate + random_1() * input.mutate_parameter_rate
      : input.mutate_parameter_rate

  function mutate_parameter(value: number) {
    return random() < output.mutate_parameter_rate
      ? value + random_1() * value
      : value
  }

  output.initial_mutate_parameter_rate = mutate_parameter(
    input.initial_mutate_parameter_rate,
  )

  output.initial_mutate_bias_rate = mutate_parameter(
    input.initial_mutate_bias_rate,
  )
  output.initial_mutate_bias_amount = mutate_parameter(
    input.initial_mutate_bias_amount,
  )

  output.initial_mutate_weight_rate = mutate_parameter(
    input.initial_mutate_weight_rate,
  )
  output.initial_mutate_weight_amount = mutate_parameter(
    input.initial_mutate_weight_amount,
  )

  output.initial_mutate_activation_rate = mutate_parameter(
    input.initial_mutate_activation_rate,
  )

  let input_layers = input.network.layers
  let output_layers = output.network.layers

  let L = input_layers.length
  for (let l = 0; l < L; l++) {
    let input_layer = input_layers[l]
    let output_layer = output_layers[l]

    let n = input_layer.length
    for (let i = 0; i < n; i++) {
      let input_neuron = input_layer[i]
      let output_neuron = output_layer[i]

      output_neuron.mutate_parameter_rate =
        random() < input_neuron.mutate_parameter_rate
          ? input_neuron.mutate_parameter_rate +
            random_1() * input_neuron.mutate_parameter_rate
          : input_neuron.mutate_parameter_rate

      function mutate_parameter(value: number) {
        return random() < output_neuron.mutate_parameter_rate
          ? value + random_1() * value
          : value
      }

      output_neuron.mutate_bias_rate = mutate_parameter(
        input_neuron.mutate_bias_rate,
      )
      output_neuron.mutate_bias_amount = mutate_parameter(
        input_neuron.mutate_bias_amount,
      )

      output_neuron.mutate_weight_rate = mutate_parameter(
        input_neuron.mutate_weight_rate,
      )
      output_neuron.mutate_weight_amount = mutate_parameter(
        input_neuron.mutate_weight_amount,
      )

      output_neuron.mutate_activation_rate = mutate_parameter(
        input_neuron.mutate_activation_rate,
      )

      output_neuron.bias =
        random() < output_neuron.mutate_bias_rate
          ? input_neuron.bias + random_1() * output_neuron.mutate_bias_amount
          : input_neuron.bias

      let input_weights = input_neuron.weights
      let output_weights = output_neuron.weights

      let W = input_weights.length
      for (let w = 0; w < W; w++) {
        output_weights[w] =
          random() < output_neuron.mutate_weight_rate
            ? input_weights[w] + random_1() * output_neuron.mutate_weight_amount
            : input_weights[w]
      }

      output_neuron.activation =
        random() < output_neuron.mutate_activation_rate
          ? random_element(activation_names)
          : input_neuron.activation
    }
  }
}
