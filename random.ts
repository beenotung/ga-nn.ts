let { floor, sqrt, log, cos, PI } = Math

export let { random } = Math

export function random_element<T>(xs: T[]): T {
  let index = floor(random() * xs.length)
  return xs[index]
}

export function random_normal(
  mean: number,
  standard_deviation: number,
): number {
  let u = 0
  let v = 0
  while (u == 0) u = random()
  while (v == 0) v = random()
  let value = sqrt(-2 * log(u)) * cos(2 * PI * v)
  return value * standard_deviation + mean
}

/**
 * @returns evenly distributed between -1 and 1
 */
export function random_1() {
  return random() * 2 - 1
}

/**
 * @description in-place update
 * */
export function shuffle(array: unknown[]): void {
  let n = array.length
  for (let i = 0; i < n; i++) {
    let j = floor(random() * n)
    if (i != j) {
      let temp = array[i]
      array[i] = array[j]
      array[j] = temp
    }
  }
}
