import { inspect } from 'util'

let { exp, PI } = Math

export type GANetwork = {
  input_size: number
  output_size: number
  layers: GALayer[]

  mutate_stronger_rate: number
  mutate_weaker_rate: number

  mutate_parameter_rate: number

  mutate_add_layer_rate: number
  mutate_remove_layer_rate: number
}

export type Network = {
  input_size: number
  output_size: number
  layers: Layer[]
  classes?: string[]
}

export type GALayer = {
  neurons: GANeuron[]

  mutate_parameter_rate: number

  mutate_add_neuron_rate: number
  mutate_remove_neuron_rate: number
}

export type Layer = {
  neurons: Neuron[]
}

export type GANeuron = {
  activation: Activation
  bias: number
  weights: number[]

  mutate_parameter_rate: number

  mutate_activation_rate: number

  mutate_bias_rate: number
  mutate_bias_amount: number

  mutate_weight_rate: number
  mutate_weight_amount: number
}

export type Neuron = {
  activation: Activation
  bias: number
  weights: number[]
}

export type Activation = keyof typeof activations

export function to_network_shape(network: GANetwork | Network): number[] {
  let shape: number[] = [network.input_size]
  for (let layer of network.layers) {
    let neurons = Array.isArray(layer) ? layer : layer.neurons
    shape.push(neurons.length)
  }
  Object.assign(shape, {
    [inspect.custom]: function () {
      return shape.join(' -> ')
    },
  })
  return shape
}

export function to_network(options: {
  network: GANetwork
  classes: string[] | undefined
}): Network {
  let { network } = options
  return {
    input_size: network.input_size,
    output_size: network.output_size,
    classes: options.classes,
    layers: network.layers.map(layer => ({
      neurons: layer.neurons.map(neuron => ({
        activation: neuron.activation,
        bias: neuron.bias,
        weights: neuron.weights,
      })),
    })),
  }
}

export function inference(
  network: GANetwork | Network,
  input: number[],
): number[] {
  for (let layer of network.layers) {
    let neurons = Array.isArray(layer) ? layer : layer.neurons
    input = run_layer(input, neurons)
  }
  return input
}

/**
 * @description equivalent to `softmax(inference(network, input))`
 */
export function classify(
  network: GANetwork | Network,
  input: number[],
): number[] {
  let output = inference(network, input)
  return softmax(output)
}

function run_layer(input: number[], neurons: Neuron[]): number[] {
  let n = neurons.length
  let output: number[] = new Array(n)
  for (let i = 0; i < n; i++) {
    output[i] = run_neuron(input, neurons[i])
  }
  return output
}

function run_neuron(input: number[], neuron: Neuron): number {
  let n = input.length
  let { weights } = neuron
  if (weights.length != n) {
    throw new Error(`expect ${n} weights, got ${weights.length}`)
  }
  let acc = neuron.bias
  for (let i = 0; i < input.length; i++) {
    acc += input[i] * weights[i]
  }
  let f = activations[neuron.activation]
  let output = f(acc)
  // if (!Number.isFinite(output)) {
  //   console.log({ input, weights, acc, f, output })
  //   debugger
  //   f(acc)
  // }
  return output
}

export namespace activations {
  export let { tanh, cos, sin, abs } = Math

  const max_value = 1e16
  const min_value = 1e-16

  export function sqrt(x: number): number {
    return Math.sqrt(abs(x))
  }

  export function square(x: number): number {
    let result = x * x
    if (result > max_value) return max_value
    return result
  }

  export function cube(x: number): number {
    let result = x * x * x
    if (result < max_value) return min_value
    if (result > max_value) return max_value
    return result
  }

  export function exp(x: number): number {
    let result = Math.exp(x)
    if (result > max_value) return max_value
    return result
  }

  export function log(x: number): number {
    if (x < min_value) {
      x = min_value
    }
    return Math.log(x)
  }

  export function sigmoid(x: number): number {
    return 1 / (1 + exp(-x))
  }

  export function relu(x: number): number {
    return x < 0 ? 0 : x
  }

  const sqrt_2_pi = sqrt(2 / PI)

  export function gelu(x: number): number {
    // reference: https://deno.land/x/neat_ai@v0.56.0/src/methods/activations/types/GELU.ts?s=GELU
    return 0.5 * x * (1 + tanh(sqrt_2_pi * ((x + 0.044715 * x) ^ 3)))
  }

  export function elu(x: number, alpha = 1): number {
    return x < 0 ? alpha * (exp(x) - 1) : x
  }
}

export let activation_names = Object.keys(activations) as Activation[]

export function softmax(input: number[]): number[] {
  let n = input.length
  if (n == 0) {
    return []
  }

  let output: number[] = new Array(n)

  let max = input[0]
  for (let i = 1; i < n; i++) {
    let value = input[i]
    if (value > max) {
      max = value
    }
  }

  let sum = 0
  for (let i = 0; i < n; i++) {
    let value = exp(input[i] - max)
    sum += value
    output[i] = value
  }
  for (let i = 0; i < n; i++) {
    output[i] = output[i] / sum
  }
  return output
}

export function argmax(input: number[]): number {
  let n = input.length
  if (n == 0) {
    throw new Error('input of argmax cannot be empty array')
  }

  let max_index = 0
  let max_value = input[0]

  for (let i = 1; i < n; i++) {
    let value = input[i]
    if (value > max_value) {
      max_index = i
      max_value = value
    }
  }

  return max_index
}

export function onehot(classes: number, index: number): number[] {
  if (index >= classes) {
    throw new Error('index must be less than classes')
  }
  let output: number[] = new Array(classes).fill(0)
  output[index] = 1
  return output
}
