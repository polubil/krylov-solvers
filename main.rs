/// Сравнить МСГ и ЛОС для несимметричной матрицы. Факторизация LU .
/// 

mod src;

use std::time::Instant;
use std::env;

use src::sparse_matrix::{SparseMatrix};
use src::vector::{Vector};
use src::solution::Solution;

use crate::src::FromFile;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let base_path = String::from("data/");
    let dir = base_path + &args[1];
    let mat = SparseMatrix::from_files(dir.clone())?;
    let y: Vector = Vector::from_files(dir.clone())?;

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