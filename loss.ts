let { log } = Math

export function mse(output: number[], target: number[]): number {
  let acc = 0
  let n = output.length
  for (let i = 0; i < n; i++) {
    let error = output[i] - target[i]
    acc += error * error
  }
  return acc / n
}

export function cross_entropy(output: number[], target: number[]): number {
  let acc = 0
  let n = output.length
  for (let i = 0; i < n; i++) {
    let predict = output[i]
    if (predict < 1e-100) {
      predict = 1e-100
    }
    acc += target[i] * log(predict)
  }
  return -acc
}
