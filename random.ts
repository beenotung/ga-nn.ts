let { floor, sqrt, log, cos, PI } = Math

export let { random } = Math

export function random_index(n: number) {
  if (n == 0) {
    throw new Error('cannot pick from empty array')
  }
  return floor(random() * n)
}

export function random_element<T>(xs: T[]): T {
  let index = random_index(xs.length)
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
 * @returns randomly updated values between 0 and 1 (exclusive)
 */
export function random_rate(rate: number) {
  let step = rate < 0.5 ? rate : 1 - rate
  if (step == 0) {
    step = 0.1
  }
  let new_rate = rate + random_1() * step
  if (new_rate <= 0) return rate
  if (new_rate >= 1) return rate
  return new_rate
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
