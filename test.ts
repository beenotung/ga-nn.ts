import {
  TrainingOptions,
  create_pool,
  evolve_pool,
  find_best_network,
} from './ga'
import { to_network_shape } from './nn'

function test() {
  let pool = create_pool({
    input_size: 2,
    output_size: 1,
    population_size: 100,
  })

  let x: number[][] = []
  let y: number[][] = []

  x.push([0, 0])
  y.push([0])

  x.push([1, 0])
  y.push([1])

  x.push([0, 1])
  y.push([1])

  x.push([0, 0])
  y.push([0])

  let training: TrainingOptions = {
    x,
    y,
  }
  let epochs = 500
  for (let epoch = 1; epoch <= epochs; epoch++) {
    evolve_pool(pool, training)
    let best = find_best_network(pool, training)
    console.log(
      epoch,
      best.fitness,
      to_network_shape(best.network).join(' -> '),
    )
  }
  let best = find_best_network(pool, training)
  console.log(
    'best:',
    best.fitness,
    to_network_shape(best.network).join(' -> '),
  )
  console.dir(best.network, { depth: 20 })
}

test()
