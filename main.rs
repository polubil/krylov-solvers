/// Сравнить МСГ и ЛОС для несимметричной матрицы. Факторизация LU .
/// 

mod src;

use std::time::Instant;

use src::sparse_matrix::{SparseMatrix};
use src::vector::{Vector};
use src::solution::Solution;

use crate::src::FromFile;

fn apply_b(
    a: &SparseMatrix,
    lu: &SparseMatrix,
    v: &Vector,
) -> Vector {
    let t = lu.solve_u(v);
    let t = a * &t;
    let t = lu.solve_l(&t);
    let t = lu.solve_lt(&t);
    let t = a.mul_transpose(&t);

    lu.solve_ut(&t)
}

fn transform_rhs(
    a: &SparseMatrix,
    lu: &SparseMatrix,
    f: &Vector,
) -> Vector {
    let t = lu.solve_l(f);
    let t = lu.solve_lt(&t);
    let t = a.mul_transpose(&t);

    lu.solve_ut(&t)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = String::from("data/B");
    let mat = SparseMatrix::from_files(
        dir.clone()
    )?;

    let y: Vector = Vector::from_files(
        dir.clone()
    )?;

    if mat.n <= 10 {
        print!("Матрица: \n");
        println!("{}", mat);
        print!("Вектор правой части: \n");
        println!("{}", y);
    }

    let msg_start = Instant::now();
    let msg_sol = Solution::msg(&mat, &y)?;
    let msg_elapsed = msg_start.elapsed();
    println!("{msg_sol}");
    println!("MSG elapsed: {:?}", msg_elapsed);

    let los_start = Instant::now();
    let los_sol = Solution::los(&mat, &y)?;
    let los_elapsed = los_start.elapsed();
    println!("{los_sol}");
    println!("LOS elapsed: {:?}", los_elapsed);

    Ok(())
}