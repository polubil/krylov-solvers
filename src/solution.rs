use std::fmt::{Display, Formatter};

use crate::{apply_b, src::{sparse_matrix::{EPS, MAX_ITER, SparseMatrix}, vector::Vector}, transform_rhs};

pub(crate) struct Solution {
    method_name: String,
    x: Vector,
    residual: Vector,
    relative_residual: f64,
    iterations_count: usize
}

impl Solution {
    pub fn msg(a: &SparseMatrix, y: &Vector) -> Result<Solution, Box<dyn std::error::Error>> {
        let method_name = String::from("Метод сопряженный градиентов");
        let mut lu = a.clone();
        lu.ilu0_in_place()?;
    
        // g = U^(-T)* A^T * L^(-T) * L^(-1) * y
        let g = transform_rhs(&a, &lu, &y);
    
        let mut x_tilde = Vector {
            v: vec![0.0; a.n],
            n: a.n
        };
        // println!("Начальная матрица: \n{A}");
        // println!("Вектор правой части: \n{y}");
        
        let bx0 = apply_b(&a, &lu, &x_tilde);
        let mut r0: Vector = &g - &bx0;
        let mut p0: Vector = r0.clone();
        
        let max_iter = unsafe { MAX_ITER };
        let eps = unsafe { EPS };
        let y_norm = y.l2();
        let mut iteration_count: usize = 0;
        for _ in 0..max_iter {
            let x_current = lu.solve_u(&x_tilde);
            let residual = y - &(a * &x_current);

            if residual.l2() / if y_norm > 0.0 { y_norm } else { 1.0 } < eps {
                break;
            }
            
            // B * p_0 = U^(-T) * A^T & L*(-T) * l^(-1) * A * U^(-1) * p_0
            let bp = apply_b(&a, &lu, &p0);
            
            let denom = &bp * &p0;
            if !denom.is_finite() || denom <= 0.0 {
                return Err("invalid denominator".into());
            }
            
            let a_k = (&r0 * &r0) / denom;
            x_tilde += a_k * &p0;
            iteration_count += 1;
            let r_next = &r0 - &(a_k * bp);
            let b_k = (&r_next * &r_next) / (&r0 * &r0);
            p0 = &r_next + &(b_k * p0);
            r0 = r_next;
        }
    
        // println!("Solution B*x_tilde = g: \n{}", x_tilde);
        // println!("Residual: {}", (r0.l2() / g_norm).abs());
        // println!("Iterations: {}", i);
    
        // x = U^(-1) * x_tilde
        let x = lu.solve_u(&x_tilde);
    
        let residual = y - &(a * &x);
    
        let y_norm = y.l2();
        let relative_residual = residual.l2() / y_norm;
        
        Ok(Solution {
            method_name: method_name,
            x: x,
            residual: residual.clone(),
            relative_residual: relative_residual,
            iterations_count: iteration_count
        })
    }

    pub fn los(a: &SparseMatrix, y: &Vector) -> Result<Solution, Box<dyn std::error::Error>> {
        let method_name = String::from("Локально оптимальная схема");
        let mut lu = a.clone();

        let mut x = Vector {
            v: vec![0.0; a.n],
            n: a.n
        };

        lu.ilu0_in_place()?;

        // r0 = L^(-1) * (y - A*x0)
        let ax0 = a * &x;
        let mut r = lu.solve_l(&(y - &ax0));

        // z0 = U^(-1) * r0
        let mut z = lu.solve_u(&r);

        // p0 = L^(-1) * A * z0
        let mut p = lu.solve_l(&(a * &z));

        let y_norm = y.l2();
 
        let max_iter = unsafe { MAX_ITER };
        let eps = unsafe { EPS };
        let mut iteration_count = 0;
        for _ in 0..max_iter {
            let alpha = (&p * &r) / (&p * &p);
            x += &(alpha * &z);
            r -= &(alpha * &p);
            iteration_count += 1;
            
            if (y - &(a * &x)).l2() / if y_norm > 0.0 { y_norm } else { 1.0 } < eps {
                break;
            }
            if iteration_count % 250 == 0 {
                r = lu.solve_l(&(y - &(a * &x)));
                z = lu.solve_u(&r);
                p = lu.solve_l(&(a * &z));
                continue;
            }
            let t = lu.solve_u(&r);
            let au = a * &t;
            let q = lu.solve_l(&au);
            let betta = - (&p * &q) / (&p * &p);
            z = &t + &(betta * &z);
            p = &q + &(betta * &p);
        }

        let residual = y - &(a * &x);

        Ok(Solution {
            method_name: method_name,
            x: x,
            relative_residual: residual.l2() / if y_norm > 0.0 { y_norm } else { 1.0 },
            residual: residual,
            iterations_count: iteration_count
        })
    }
}

impl Display for Solution {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        writeln!(f,
            // Решение: \n{}
            // Невязка: \n{}
            "
            {}:
            Относительная невязка: {}
            Количество итераций: {}",
            self.method_name, 
            // self.x, 
            // self.residual, 
            self.relative_residual, 
            self.iterations_count
        )?;
        Ok(())
    }
}