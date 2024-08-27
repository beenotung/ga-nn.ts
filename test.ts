import {
  TrainingOptions,
  create_pool,
  evolve_pool,
  find_best_network,
} from './ga'
import { to_network_shape } from './nn'

let { cos, PI } = Math

function f(x: number) {
  return cos(x * PI)
}

function test() {
  let pool = create_pool({
    input_size: 1,
    output_size: 1,
    population_size: 100,
  })
  let n_sample = 1000
  let x: number[][] = new Array(n_sample)
  let y: number[][] = new Array(n_sample)
  for (let i = 0; i < n_sample; i++) {
    let input = (i / n_sample) * 2 - 1
    x[i] = [input]
    y[i] = [f(input)]
  }
  let training: TrainingOptions = {
    x,
    y,
  }
  let epochs = 500
  for (let epoch = 1; epoch <= epochs; epoch++) {
    evolve_pool(pool, training)
    let best = find_best_network(pool, training)
    console.log(epoch, best.fitness, to_network_shape(best.network).toString())
  }
  let best = find_best_network(pool, training)
  console.log('best:', best.fitness, to_network_shape(best.network).toString())
  console.dir(best.network, { depth: 20 })
}

test()
