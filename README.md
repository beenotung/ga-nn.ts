# ga-nn.ts

Evolve neural network architectures and parameters using genetic algorithm.

[![npm Package Version](https://img.shields.io/npm/v/ga-nn.ts)](https://www.npmjs.com/package/ga-nn.ts)
[![Minified Package Size](https://img.shields.io/bundlephobia/min/ga-nn.ts)](https://bundlephobia.com/package/ga-nn.ts)
[![Minified and Gzipped Package Size](https://img.shields.io/bundlephobia/minzip/ga-nn.ts)](https://bundlephobia.com/package/ga-nn.ts)

Efficiently explore diverse network designs.

Perfect for tasks requiring adaptive learning solutions without traditional back-propagation.

## Features

- Lightweight, zero-dependency
- Typescript support
- Isomorphic package: works in Node.js and browsers

## Installation

```bash
npm install ga-nn.ts
```

You can also install `ga-nn.ts` with [pnpm](https://pnpm.io/), [yarn](https://yarnpkg.com/), or [slnpm](https://github.com/beenotung/slnpm)

## Usage Example

Complete example see [test.ts](./test.ts)

```typescript
import {} from 'ga-nn.ts'
```

## Typescript Signature

Main types and functions:

```typescript
export function create_pool(options: PoolOption): Pool

export type PoolOption = {
  population_size: number
  input_size: number
  output_size: number
  classes?: string[]
}

/**
 * @description run below steps once:
 *   1. evaluate
 *   2. select
 *   3. crossover
 *   4. mutate
 */
export function evolve_pool(pool: Pool, training: TrainingOptions): void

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
      /**
       * @returns {number} fitness score (higher is better, can be negative)
       */
      evaluate(network: GANetwork): number
    }

export function find_best_network(
  pool: Pool,
  training: TrainingOptions,
): {
  network: GANetwork
  fitness?: number
}

export function inference(
  network: GANetwork | Network,
  input: number[],
): number[]

/**
 * @description equivalent to `softmax(inference(network, input))`
 */
export function classify(
  network: GANetwork | Network,
  input: number[],
): number[]
```

Data types of the network:

<details>
<summary>minimum runnable network</summary>

```typescript
export type Network = {
  input_size: number
  output_size: number
  layers: Layer[]
  classes?: string[]
}
export type Layer = {
  neurons: Neuron[]
}

export type Neuron = {
  activation: Activation
  bias: number
  weights: number[]
}
```

</details>

<details>
<summary>activation functions</summary>

```typescript
export type Activation = keyof typeof activations
export let activation_names: Activation[]

export let activations = {
  tanh   (x: number): number,
  cos    (x: number): number,
  sin    (x: number): number,
  abs    (x: number): number,
  sqrt   (x: number): number,
  square (x: number): number,
  cube   (x: number): number,
  exp    (x: number): number,
  sigmoid(x: number): number,
  relu   (x: number): number,
  gelu   (x: number): number,
  elu    (x: number, alpha?: number): number,
}
```

<details>
<summary>helper functions for classification</summary>

```typescript
export function softmax(input: number[]): number[]

export function argmax(input: number[]): number

export function onehot(classes: number, index: number): number[]
```

</details>

<details>
<summary>evolving gene</summary>

```typescript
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

export type GALayer = {
  neurons: GANeuron[]

  mutate_parameter_rate: number

  mutate_add_neuron_rate: number
  mutate_remove_neuron_rate: number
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
```

</details>

Helper functions for the ga pool and gene:

```typescript
/**
 * @description helper function calling evolve_pool() in for-loop
 */
export declare function evolve_iterate(
  options: {
    pool: Pool
    training: TrainingOptions
    callback?: (epoch: number) => void
  } & (
    | {
        epochs: number
      }
    | {
        /** @description mse (mean square error) */
        max_loss: number
      }
    | {
        min_fitness: number
      }
    | {
        timeout: number
      }
  ),
): void

export function to_network_shape(network: GANetwork | Network): number[]

export function to_network(options: {
  network: GANetwork
  classes: string[] | undefined
}): Network

export function to_gene(options: {
  network: Network
  classes: string[] | undefined
}): Gene
```

Some types and functions are omitted in README for simplicity. See the complete list from the npm package.

## License

This project is licensed with [BSD-2-Clause](./LICENSE)

This is free, libre, and open-source software. It comes down to four essential freedoms [[ref]](https://seirdy.one/2021/01/27/whatsapp-and-the-domestication-of-users.html#fnref:2):

- The freedom to run the program as you wish, for any purpose
- The freedom to study how the program works, and change it so it does your computing as you wish
- The freedom to redistribute copies so you can help others
- The freedom to distribute copies of your modified versions to others
