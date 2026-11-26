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
    let dir = String::from("data/H20");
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

    let msg_none_start = Instant::now();
    let msg_none_sol = Solution::msg(&mat, &y, src::solution::Preconditioner::None)?;
    let msg_none_elapsed = msg_none_start.elapsed();
    println!("{msg_none_sol}");
    println!("MSG None elapsed: {:?}", msg_none_elapsed);

    let msg_diagonal_start = Instant::now();
    let msg_diagonal_sol = Solution::msg(&mat, &y, src::solution::Preconditioner::Diagonal)?;
    let msg_diagonal_elapsed = msg_diagonal_start.elapsed();
    println!("{msg_diagonal_sol}");
    println!("MSG Diagonal elapsed: {:?}", msg_diagonal_elapsed);

    let msg_start = Instant::now();
    let msg_sol = Solution::msg(&mat, &y, src::solution::Preconditioner::ILU)?;
    let msg_elapsed = msg_start.elapsed();
    println!("{msg_sol}");
    println!("MSG ILU elapsed: {:?}", msg_elapsed);

    let los_none_start = Instant::now();
    let los_none_sol = Solution::los(&mat, &y, src::solution::Preconditioner::None)?;
    let los_none_elapsed = los_none_start.elapsed();
    println!("{los_none_sol}");
    println!("LOS None elapsed: {:?}", los_none_elapsed);

    let los_diagonal_start = Instant::now();
    let los_diagonal_sol = Solution::los(&mat, &y, src::solution::Preconditioner::Diagonal)?;
    let los_diagonal_elapsed = los_diagonal_start.elapsed();
    println!("{los_diagonal_sol}");
    println!("LOS Diagonal elapsed: {:?}", los_diagonal_elapsed);

    let los_start = Instant::now();
    let los_sol = Solution::los(&mat, &y, src::solution::Preconditioner::ILU)?;
    let los_elapsed = los_start.elapsed();
    println!("{los_sol}");
    println!("LOS ILU elapsed: {:?}", los_elapsed);

    Ok(())
}