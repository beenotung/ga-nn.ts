import { csv_to_json, from_csv } from '@beenotung/tslib/csv'
import { readFileSync, writeFileSync } from 'fs'
import {
  TrainingOptions,
  create_pool,
  evolve_iterate,
  evolve_pool,
  find_best_network,
} from './ga'
import {
  GANetwork,
  Network,
  classify,
  inference,
  to_network,
  to_network_shape,
} from './nn'

let { cos, floor } = Math

function setup_x_or() {
  let classes = ['false', 'true']
  let x: number[][] = []
  let y: number[] = []

  x.push([0, 0])
  y.push(0)

  x.push([1, 0])
  y.push(1)

  x.push([0, 1])
  y.push(1)

  x.push([1, 1])
  y.push(0)

  return {
    input_size: 2,
    output_size: 2,
    x,
    y,
    classes,
  }
}

function setup_cos() {
  let x: number[][] = []
  let y: number[][] = []

  let n = 1000
  for (let i = 0; i <= n; i++) {
    let input = ((i / n) * 2 - 1) * Math.PI
    let output = cos(input)
    x.push([input])
    y.push([output])
  }

  return {
    input_size: 1,
    output_size: 1,
    x,
    y,
    classes: undefined,
  }
}

function setup_iris() {
  let rows = csv_to_json(from_csv(readFileSync('res/Iris.csv').toString()))

  let classes = Array.from(new Set(rows.map(row => row.Species)))

  let x: number[][] = rows.map(row => [
    +row.SepalLengthCm,
    +row.SepalWidthCm,
    +row.PetalLengthCm,
    +row.PetalWidthCm,
  ])
  let y: number[] = rows.map(row => classes.indexOf(row.Species))

  return {
    input_size: 4,
    output_size: classes.length,
    x,
    y,
    classes,
  }
}

let { x, y, input_size, output_size, classes } = setup_iris()

let training = { x, y }

function train() {
  let pool = create_pool({
    input_size,
    output_size,
    classes,
    population_size: 20,
  })
  evolve_iterate({
    pool,
    training,
    epochs: 5000,
    max_loss: 1e-16,
    callback(epoch) {
      let best = find_best_network(pool, training)
      console.log(
        epoch,
        best.fitness,
        to_network_shape(best.network).join(' -> '),
      )
    },
  })
  let { fitness, network } = find_best_network(pool, training)
  console.log('best:', fitness, to_network_shape(network).join(' -> '))
  // console.dir(best.network, { depth: 20 })
  writeFileSync(
    'best.json',
    JSON.stringify(
      {
        fitness,
        net: to_network({ network, classes: pool.classes }),
        network,
      },
      null,
      2,
    ),
  )
}

function test() {
  let network = require('./best.json').net as Network
  let run_network = network.classes ? classify : inference
  for (let i = 0; i < x.length; i++) {
    let output = run_network(network, x[i])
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
