import {
  Activation,
  GALayer,
  GANetwork,
  GANeuron,
  Network,
  activation_names,
  classify,
  inference,
  onehot,
} from './nn'
import {
  random_1,
  random_element,
  random_index,
  random_normal,
  random_rate,
  shuffle,
} from './random'

let { random, sqrt } = Math

export type Gene = {
  network: GANetwork
}

export function to_gene(options: {
  network: Network
  classes: string[] | undefined
}): Gene {
  let { network } = options
  let gene = random_gene({ input_size: 1, output_size: 1 })
  gene.network.layers = network.layers.map(layer => {
    let ga_layer = random_layer(1, 1)
    ga_layer.neurons = layer.neurons.map(neuron => {
      let ga_neuron = random_neuron(1, 1)
      ga_neuron.bias = neuron.bias
      ga_neuron.weights = neuron.weights
      ga_neuron.activation = neuron.activation
      return ga_neuron
    })
    return ga_layer
  })
  return gene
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

      mutate_stronger_rate: 1,
      mutate_weaker_rate: 1,

      mutate_parameter_rate: 1,

      mutate_add_layer_rate: 0.5,
      mutate_remove_layer_rate: 0.5,
    },
  }
}

function random_layer(n_in: number, n_out: number): GALayer {
  let neurons: GANeuron[] = []
  for (let i = 0; i < n_out; i++) {
    neurons[i] = random_neuron(n_in, n_out)
  }
  return {
    neurons,

    mutate_parameter_rate: 1,

    mutate_add_neuron_rate: 0.5,
    mutate_remove_neuron_rate: 0.5,
  }
}

function random_neuron(n_in: number, n_out: number): GANeuron {
  let activation = random_element(activation_names)
  let weights: number[] = []
  for (let i = 0; i < n_in; i++) {
    weights[i] = random_weight(activation, n_in, n_out)
  }
  return {
    activation,
    bias: 0,
    weights,

    mutate_parameter_rate: 1,

    mutate_bias_rate: 1,
    mutate_bias_amount: 1,

    mutate_weight_rate: 1,
    mutate_weight_amount: 1,

    mutate_activation_rate: 1,
  }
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
  classes?: string[]
}

export type Pool = {
  genes: Gene[]
  classes?: string[]
}

export function create_pool(options: PoolOption): Pool {
  let n = options.population_size
  let genes: Gene[] = new Array(n)
  for (let i = 0; i < n; i++) {
    genes[i] = random_gene(options)
  }
  return {
    genes,
    classes: options.classes,
  }
}

export type TrainingOptions =
  | {
      x: number[][]
      y: number[][] | number[]
    }
  | {
      /**
       * @returns {GANetwork} the winner (if any)
       * @returns {null | undefined} or no winner
       */
      compete(a: GANetwork, b: GANetwork): GANetwork | null | undefined
    }
  | {
      evaluate(network: GANetwork): number
    }

/**
 * @description run below steps once:
 *   1. evaluate
 *   2. select
 *   3. crossover
 *   4. mutate
 */
export function evolve_pool(pool: Pool, training: TrainingOptions) {
  let { genes } = pool
  let population_size = genes.length

  if (population_size == 0) {
    throw new Error('empty populate pool')
  }

  let run_network = pool.classes ? classify : inference

  let n_output = pool.classes?.length || genes[0].network.output_size

  shuffle(genes)
  if ('x' in training && 'y' in training) {
    let { x, y } = training
    if (x.length != y.length) {
      throw new Error('number of x and y mismatch')
    }
    let n_data = x.length
    let fitness: number[] = new Array(population_size)
    for (let p = 0; p < population_size; p++) {
      let { network } = genes[p]
      let mse = 0
      for (let i = 0; i < n_data; i++) {
        let output = run_network(network, x[i])
        let answer = y[i]
        if (!Array.isArray(answer)) {
          answer = onehot(n_output, answer)
        }
        for (let i = 0; i < n_output; i++) {
          let error = output[i] - answer[i]
          mse += error * error
        }
      }
      mse /= n_data
      fitness[p] = -mse
    }
    evolve_with_fitness(fitness)
  } else if ('evaluate' in training) {
    let { evaluate } = training
    let fitness: number[] = new Array(population_size)
    for (let p = 0; p < population_size; p++) {
      fitness[p] = evaluate(genes[p].network)
    }
    evolve_with_fitness(fitness)
  } else if ('compete' in training) {
    let { compete } = training
    for (let p = 1; p < population_size; p += 2) {
      let a = genes[p - 1]
      let b = genes[p]
      let winner = compete(a.network, b.network)
      if (winner == a.network) {
        evolve_with_winner(a, b)
      } else if (winner == b.network) {
        evolve_with_winner(b, a)
      } else {
        evolve_without_winner(a, b)
      }
    }
  } else {
    throw new Error(
      'invalid training parameter, expect {x,y} or compete(), or evaluate() inside',
    )
  }

  function evolve_with_fitness(fitness: number[]) {
    for (let p = 1; p < population_size; p += 2) {
      let a = genes[p - 1]
      let b = genes[p]
      /* prefer higher fitness */
      let a_fitness = fitness[p - 1]
      let b_fitness = fitness[p]
      if (a_fitness > b_fitness) {
        evolve_with_winner(a, b)
        continue
      }
      if (b_fitness > a_fitness) {
        evolve_with_winner(b, a)
        continue
      }
      /* same fitness, prefer less parameters */
      let a_parameters = count_parameters(a.network)
      let b_parameters = count_parameters(b.network)
      if (a_parameters < b_parameters) {
        evolve_with_winner(a, b)
        continue
      }
      if (b_parameters < a_parameters) {
        evolve_with_winner(b, a)
        continue
      }
      /* same number of parameters, prefer shorter network */
      let a_layers = a.network.layers.length
      let b_layers = b.network.layers.length
      if (a_layers < b_layers) {
        evolve_with_winner(a, b)
        continue
      }
      if (b_layers < a_layers) {
        evolve_with_winner(b, a)
        continue
      }
      evolve_without_winner(a, b)
    }
  }

  function evolve_with_winner(strong: Gene, weak: Gene) {
    crossover(strong, weak, weak)
    if (random() < strong.network.mutate_stronger_rate) {
      mutate(strong, strong)
    }
    if (random() < strong.network.mutate_weaker_rate) {
      mutate(weak, weak)
    }
  }

  function evolve_without_winner(a: Gene, b: Gene) {
    mutate(a, a)
    mutate(b, b)
  }
}

/**
 * @description helper function calling evolve_pool() in for-loop
 */
export function evolve_iterate(
  options: {
    pool: Pool
    training: TrainingOptions
    callback?: (epoch: number) => void
  } & (
    | { epochs: number }
    | {
        /** @description mse (mean square error) */
        max_loss: number
      }
    | { min_fitness: number }
    | { timeout: number }
  ),
) {
  let { pool, training, callback } = options
  let startTime = Date.now()
  let epoch = 0
  let check_terminate = (() => {
    let check_timeout =
      'timeout' in options
        ? () => startTime + options.timeout < Date.now()
        : null

    let check_epoch = () =>
      'epochs' in options ? epoch >= options.epochs : null

    let check_loss =
      'max_loss' in options
        ? (() => {
            if (!('x' in training && 'y' in training)) {
              throw new Error(
                'missing x and y in training options when max_loss is given',
              )
            }
            return () => {
              let mse = -find_best_network(pool, training).fitness!
              return mse < options.max_loss
            }
          })()
        : null

    let check_fitness =
      'min_fitness' in options
        ? (() => {
            if (!('compete' in training)) {
              throw new Error(
                'missing compete() in training options wheen min_fitness is given',
              )
            }
            return () => {
              let fitness = find_best_network(pool, training).fitness!
              return fitness >= options.min_fitness
            }
          })()
        : null

    return () => {
      if (check_timeout && check_timeout()) return true
      if (check_epoch && check_epoch()) return true
      if (check_loss && check_loss()) return true
      if (check_fitness && check_fitness()) return true
      return false
    }
  })()
  for (;;) {
    epoch++
    evolve_pool(pool, training)
    if (callback) {
      callback(epoch)
    }
    if (check_terminate()) {
      break
    }
  }
}

export function count_parameters(network: GANetwork): number {
  let parameters = 0
  for (let layer of network.layers) {
    let n_in = layer.neurons[0].weights.length
    let n_out = layer.neurons.length
    parameters += (n_in + 1) * n_out
  }
  return parameters
}

export function find_best_network(
  pool: Pool,
  training: TrainingOptions,
): {
  network: GANetwork
  fitness?: number
} {
  let { genes } = pool
  let population_size = genes.length

  if (population_size == 0) {
    throw new Error('empty populate pool')
  }

  let run_network = pool.classes ? classify : inference
  let n_output = pool.classes?.length || genes[0].network.output_size

  if ('x' in training && 'y' in training) {
    let { x, y } = training
    if (x.length != y.length) {
      throw new Error('number of x and y mismatch')
    }
    let n_data = x.length

    function evaluate(network: GANetwork) {
      let mse = 0
      for (let i = 0; i < n_data; i++) {
        let output = run_network(network, x[i])
        let answer = y[i]
        if (!Array.isArray(answer)) {
          answer = onehot(n_output, answer)
        }
        for (let i = 0; i < n_output; i++) {
          let error = output[i] - answer[i]
          mse += error * error
        }
      }
      mse /= n_data
      return -mse
    }

    let best_index = 0
    let best_fitness = evaluate(genes[0].network)

    for (let index = 1; index < population_size; index++) {
      let fitness = evaluate(genes[index].network)
      if (fitness > best_fitness) {
        best_index = index
        best_fitness = fitness
      }
    }

    return { network: genes[best_index].network, fitness: best_fitness }
  } else if ('evaluate' in training) {
    let { evaluate } = training

    let best_index = 0
    let best_fitness = evaluate(genes[0].network)

    for (let index = 1; index < population_size; index++) {
      let fitness = evaluate(genes[index].network)
      if (fitness > best_fitness) {
        best_index = index
        best_fitness = fitness
      }
    }

    return { network: genes[best_index].network, fitness: best_fitness }
  } else if ('compete' in training) {
    let { compete } = training

    let best_network = genes[0].network

    for (let index = 1; index < population_size; index++) {
      best_network = compete(best_network, genes[index].network) || best_network
    }

    return { network: best_network }
  } else {
    throw new Error(
      'invalid training parameter, expect {x,y} or compete(), or evaluate() inside',
    )
  }
}

/**
 * TODO handle case when architecture are different
 * @param a {Gene} a parent
 * @param b {Gene} b parent
 * @param c {Gene} child
 */
function crossover(a: Gene, b: Gene, c: Gene) {
  let a_network = a.network
  let b_network = b.network
  let c_network = c.network

  c_network.mutate_stronger_rate = crossover_number(
    a_network.mutate_stronger_rate,
    b_network.mutate_stronger_rate,
  )
  c_network.mutate_weaker_rate = crossover_number(
    a_network.mutate_weaker_rate,
    b_network.mutate_weaker_rate,
  )
  c_network.mutate_parameter_rate = crossover_number(
    a_network.mutate_parameter_rate,
    b_network.mutate_parameter_rate,
  )
  c_network.mutate_add_layer_rate = crossover_number(
    a_network.mutate_add_layer_rate,
    b_network.mutate_add_layer_rate,
  )
  c_network.mutate_remove_layer_rate = crossover_number(
    a_network.mutate_remove_layer_rate,
    b_network.mutate_remove_layer_rate,
  )

  let a_layers = a_network.layers
  let b_layers = b_network.layers
  let c_layers = c_network.layers

  let L = random() < 0.5 ? a_layers.length : b_layers.length
  if (c_layers.length > L) {
    c_layers.length = L
    // TODO shrink / expand last layer neurons
  }

  for (let l = 0; l < L; l++) {
    let a_layer = a_layers[l]
    let b_layer = b_layers[l]
    let c_layer = c_layers[l]

    if (!a_layer) {
      let n_in = b_layer.neurons[0].weights.length
      let n_out = b_layer.neurons.length
      a_layer = random_layer(n_in, n_out)
    } else if (!b_layer) {
      let n_in = a_layer.neurons[0].weights.length
      let n_out = a_layer.neurons.length
      b_layer = random_layer(n_in, n_out)
    }

    if (!c_layer) {
      let n_in = a_layer.neurons[0].weights.length
      let n_out = a_layer.neurons.length
      c_layer = random_layer(n_in, n_out)
      c_layers[l] = c_layer
    }

    c_layer.mutate_parameter_rate = crossover_number(
      a_layer.mutate_parameter_rate,
      b_layer.mutate_parameter_rate,
    )
    c_layer.mutate_add_neuron_rate = crossover_number(
      a_layer.mutate_add_neuron_rate,
      b_layer.mutate_add_neuron_rate,
    )
    c_layer.mutate_remove_neuron_rate = crossover_number(
      a_layer.mutate_remove_neuron_rate,
      b_layer.mutate_remove_neuron_rate,
    )

    let n_in = l == 0 ? c_network.input_size : c_layers[l - 1].neurons.length

    let n_out =
      l + 1 == L
        ? c_network.output_size
        : random() < 0.5
        ? a_layer.neurons.length
        : b_layer.neurons.length

    while (c_layer.neurons.length > n_out) {
      let index = random_index(c_layer.neurons.length)
      c_layer.neurons.splice(index, 1)
    }

    for (let i = 0; i < n_out; i++) {
      let a_neuron = a_layer.neurons[i]
      let b_neuron = b_layer.neurons[i]
      let c_neuron = c_layer.neurons[i]

      if (!a_neuron) {
        a_neuron = random_neuron(n_in, n_out)
      } else if (!b_neuron) {
        b_neuron = random_neuron(n_in, n_out)
      }

      if (!c_neuron) {
        c_neuron = random_neuron(n_in, n_out)
        c_layer.neurons.push(c_neuron)
      }

      c_neuron.mutate_parameter_rate = crossover_number(
        a_neuron.mutate_parameter_rate,
        b_neuron.mutate_parameter_rate,
      )
      c_neuron.mutate_bias_rate = crossover_number(
        a_neuron.mutate_bias_rate,
        b_neuron.mutate_bias_rate,
      )
      c_neuron.mutate_bias_amount = crossover_number(
        a_neuron.mutate_bias_amount,
        b_neuron.mutate_bias_amount,
      )
      c_neuron.mutate_weight_rate = crossover_number(
        a_neuron.mutate_weight_rate,
        b_neuron.mutate_weight_rate,
      )
      c_neuron.mutate_weight_amount = crossover_number(
        a_neuron.mutate_weight_amount,
        b_neuron.mutate_weight_amount,
      )
      c_neuron.mutate_activation_rate = crossover_number(
        a_neuron.mutate_activation_rate,
        b_neuron.mutate_activation_rate,
      )

      let r = random()

      c_neuron.bias = a_neuron.bias * r + b_neuron.bias * (1 - r)
      c_neuron.activation =
        random() < 0.5 ? a_neuron.activation : b_neuron.activation

      let a_weights = a_neuron.weights
      let b_weights = b_neuron.weights
      let c_weights = c_neuron.weights

      // TODO expand/shrink a and b weight if different from n_in

      if (a_weights.length != n_in) {
        a_weights = a_weights.slice()
        while (a_weights.length > n_in) {
          let index = random_index(a_weights.length)
          a_weights.splice(index, 1)
        }
      }
      if (b_weights.length != n_in) {
        b_weights = b_weights.slice()
        while (b_weights.length > n_in) {
          let index = random_index(b_weights.length)
          b_weights.splice(index, 1)
        }
      }
      while (a_weights.length < n_in) {
        let index = random_index(a_weights.length)
        a_weights.splice(index, 0, b_weights[index])
      }
      while (b_weights.length < n_in) {
        let index = random_index(b_weights.length)
        b_weights.splice(index, 0, b_weights[index])
      }

      while (c_weights.length > n_in) {
        let index = random_index(c_weights.length)
        c_weights.splice(index, 1)
      }

      for (let w = 0; w < n_in; w++) {
        r = random()
        c_weights[w] = a_weights[w] * r + b_weights[w] * (1 - r)
      }
    }
  }
}

function crossover_number(a: number, b: number) {
  let r = random()
  return a * r + b * (1 - r)
}

function mutate(input: Gene, output: Gene) {
  let input_network = input.network
  let output_network = output.network

  output_network.mutate_parameter_rate =
    random() < input_network.mutate_parameter_rate
      ? random_rate(input_network.mutate_parameter_rate)
      : input_network.mutate_parameter_rate

  function mutate_parameter(value: number) {
    return random() < output_network.mutate_parameter_rate
      ? random_rate(value)
      : value
  }
  output_network.mutate_stronger_rate = mutate_parameter(
    input_network.mutate_stronger_rate,
  )
  output_network.mutate_weaker_rate = mutate_parameter(
    input_network.mutate_weaker_rate,
  )
  output_network.mutate_add_layer_rate = mutate_parameter(
    input_network.mutate_add_layer_rate,
  )
  output_network.mutate_remove_layer_rate = mutate_parameter(
    input_network.mutate_remove_layer_rate,
  )

  let input_layers = input.network.layers
  let output_layers = output.network.layers

  let L = input_layers.length
  if (output_layers.length > L) {
    output_layers.length = L
  }

  // mutate weights
  for (let l = 0; l < L; l++) {
    let input_layer = input_layers[l]
    let output_layer = output_layers[l]

    output_layer.mutate_parameter_rate =
      random() < input_layer.mutate_parameter_rate
        ? random_rate(input_layer.mutate_parameter_rate)
        : input_layer.mutate_parameter_rate

    function mutate_parameter(value: number) {
      return random() < output_layer.mutate_parameter_rate
        ? random_rate(value)
        : value
    }

    output_layer.mutate_add_neuron_rate = mutate_parameter(
      input_layer.mutate_add_neuron_rate,
    )
    output_layer.mutate_remove_neuron_rate = mutate_parameter(
      input_layer.mutate_remove_neuron_rate,
    )

    let n = input_layer.neurons.length
    if (output_layer.neurons.length > n) {
      output_layer.neurons.length = n
    }

    for (let i = 0; i < n; i++) {
      let input_neuron = input_layer.neurons[i]
      let output_neuron = output_layer.neurons[i]

      output_neuron.mutate_parameter_rate =
        random() < input_neuron.mutate_parameter_rate
          ? random_rate(input_neuron.mutate_parameter_rate)
          : input_neuron.mutate_parameter_rate

      function mutate_parameter_rate(value: number) {
        return random() < output_neuron.mutate_parameter_rate
          ? random_rate(value)
          : value
      }

      function mutate_parameter_amount(value: number) {
        return random() < output_neuron.mutate_parameter_rate
          ? value + random_1() * value
          : value
      }

      output_neuron.mutate_bias_rate = mutate_parameter_rate(
        input_neuron.mutate_bias_rate,
      )
      output_neuron.mutate_bias_amount = mutate_parameter_amount(
        input_neuron.mutate_bias_amount,
      )

      output_neuron.mutate_weight_rate = mutate_parameter_rate(
        input_neuron.mutate_weight_rate,
      )
      output_neuron.mutate_weight_amount = mutate_parameter_amount(
        input_neuron.mutate_weight_amount,
      )

      output_neuron.mutate_activation_rate = mutate_parameter_rate(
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

    let next_layer = output_layers[l + 1]

    // mutate add neuron
    if (next_layer && random() < output_layer.mutate_add_neuron_rate) {
      n++
      let n_in = output_layer.neurons[0].weights.length
      let n_out = n
      output_layer.neurons.push(random_neuron(n_in, n_out))

      let next_n_in = n_out
      let next_n_out = next_layer.neurons.length
      for (let next_layer_neuron of next_layer.neurons) {
        next_layer_neuron.weights.push(
          random_weight(next_layer_neuron.activation, next_n_in, next_n_out),
        )
      }
    }

    // mutate remove neuron
    if (
      next_layer &&
      n > 1 &&
      random() < output_layer.mutate_remove_neuron_rate
    ) {
      let index = random_index(n)
      output_layer.neurons.splice(index, 1)
      n--

      for (let output_layer_neuron of next_layer.neurons) {
        output_layer_neuron.weights.splice(index, 1)
      }
    }
  }

  // mutate add layer
  if (random() < output_network.mutate_add_layer_rate) {
    // e.g. mutate 3:1 into 3:3 -> 3:1
    let index = random_index(L)
    let n_in = output_network.layers[index].neurons[0].weights.length
    let n_out = n_in
    let new_layer = random_layer(n_in, n_out)
    output_network.layers.splice(index, 0, new_layer)
    L++
  }

  // mutate remove layer
  if (L > 1 && random() < output_network.mutate_remove_layer_rate) {
    // e.g. mutate 3:2 -> 2:1 into 3:1
    let index = random_index(L - 1)
    let n_in = output_network.layers[index].neurons[0].weights.length
    let n_out = output_network.layers[index + 1].neurons.length
    let new_layer = random_layer(n_in, n_out)
    output_network.layers.splice(index, 2, new_layer)
    L--
  }
}
