let { cos, PI } = Math

function sphere(xs: number[]): number {
  let n = xs.length
  let acc = 0
  for (let i = 0; i < n; i++) {
    let x = xs[i]
    acc += x * x
  }
  return acc
}

function rastrigin(xs: number[]): number {
  let n = xs.length
  let acc = 10 * n
  for (let i = 0; i < n; i++) {
    let x = xs[i]
    acc += x * x - 10 * cos(2 * PI * x)
  }
  return acc
}

function rosenbrock(xs: number[]): number {
  let n = xs.length
  let acc = 10 * n
  for (let i = 0; i < n - 1; i++) {
    acc += 100 * (xs[i + 1] - xs[i] ** 2) ** 2 + (xs[i] - 1) ** 2
  }
  return acc
}
