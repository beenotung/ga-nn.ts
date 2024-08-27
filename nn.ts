export type Network = {
  input_size: number
  output_size: number
  layers: Layer[]
}

export type Layer = Neuron[]

export type Neuron = {
  bias: number
  weights: number[]
  activation: Activation
}

export type Activation = keyof typeof activations

export function inference(network: Network, input: number[]): number[] {
  for (let neurons of network.layers) {
    input = run_layer(input, neurons)
  }
  return input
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
  let { weights } = neuron
  let acc = neuron.bias
  for (let i = 0; i < input.length; i++) {
    acc += input[i] * weights[i]
  }
  let f = activations[neuron.activation]
  return f(acc)
}

export namespace activations {
  let { sqrt, exp, PI } = Math

  export let { tanh } = Math

  export function sigmoid(x: number): number {
    return 1 / (1 + exp(-x))
  }

  export function relu(x: number): number {
    return x < 0 ? 0 : x
  }

  export function gelu(x: number): number {
    // reference: https://deno.land/x/neat_ai@v0.56.0/src/methods/activations/types/GELU.ts?s=GELU
    return 0.5 * x * (1 + tanh(sqrt(2 / PI) * ((x + 0.044715 * x) ^ 3)))
  }

  export function elu(x: number, alpha = 1): number {
    return x < 0 ? alpha * (exp(x) - 1) : x
  }
}

export let activation_names = Object.keys(activations) as Activation[]
