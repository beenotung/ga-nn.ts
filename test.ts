import { writeFileSync } from 'fs'
import {
  TrainingOptions,
  create_pool,
  evolve_pool,
  find_best_network,
} from './ga'
import { GANetwork, inference, to_network, to_network_shape } from './nn'

let { cos, floor } = Math

let x: number[][] = []
let y: number[][] = []

function setup_x_or() {
  x.push([0, 0])
  y.push([0])

  x.push([1, 0])
  y.push([1])

  x.push([0, 1])
  y.push([1])

  x.push([1, 1])
  y.push([0])
}

function setup_cos() {
  let n = 1000
  for (let i = 0; i <= n; i++) {
    let input = ((i / n) * 2 - 1) * Math.PI
    let output = cos(input)
    x.push([input])
    y.push([output])
  }
}

// setup_x_or()
setup_cos()

let training: TrainingOptions = {
  x,
  y,
}

function train() {
  let pool = create_pool({
    input_size: x[0].length,
    output_size: y[0].length,
    population_size: 20,
  })

  let epochs = 5000
  for (let epoch = 1; epoch <= epochs; epoch++) {
    evolve_pool(pool, training)
    let best = find_best_network(pool, training)
    console.log(
      epoch,
      best.fitness,
      to_network_shape(best.network).join(' -> '),
    )
    if (best.fitness == 0) {
      break
    }
  }
  let best = find_best_network(pool, training)
  console.log(
    'best:',
    best.fitness,
    to_network_shape(best.network).join(' -> '),
  )
  // console.dir(best.network, { depth: 20 })
  writeFileSync('best.json', JSON.stringify(best, null, 2))
}

function test() {
  let network = require('./best.json').network as GANetwork
  for (let i = 0; i < x.length; i++) {
    let output = inference(network, x[i])
    console.log(i, '(', x[i], '->', y[i], ')', output)
  }
}

train()

if (x.length > 10) {
  let sample_x = []
  let sample_y = []
  for (let i = 0; i < x.length; i += floor(x.length / 10)) {
    sample_x.push(x[i])
    sample_y.push(y[i])
  }
  x = sample_x
  y = sample_y
}

test()
