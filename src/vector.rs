use std::ops::{Add, AddAssign, Mul, Sub, SubAssign};
use std::{fs};
use std::fmt::{Display, Formatter};

use crate::src::FromFile;

pub struct Vector {
    pub(crate) v: Vec<f64>,
    pub(crate) n: usize
}

impl FromFile for Vector {
    fn from_files(dir_with_files: String) -> Result<Vector, Box<dyn std::error::Error>> {
        let dir_base = dir_with_files.trim().to_owned();
        let vec = fs::read_to_string(dir_base + "/pr.txt")?;
        let vec_parts: Vec<f64> = vec
        .split_whitespace()
        .into_iter()
        .map(|e| e.parse::<f64>().unwrap()).collect();
        let n = vec_parts.len();
        let v = Vector {
            v: vec_parts,
            n: n
        };
        Ok(v)
    }
}

impl Display for Vector {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        for v in self.v.iter() {
            writeln!(f, "{v:10.14}")?;
        }
        Ok(())
    }
}

// mult

impl Mul<f64> for &Vector {
    type Output = Vector;

    fn mul(self, u: f64) -> Vector {
        Vector {
            v: self.v.iter().map(|x| x * u).collect(),
            n: self.n,
        }
    }
}

impl Mul<&Vector> for f64 {
    type Output = Vector;

    fn mul(self, u: &Vector) -> Vector {
        u * self
    }
}


impl Mul<Vector> for Vector {
    type Output = f64;
    fn mul(self, u: Vector) -> f64 {
        &self * &u
    }
}

impl Mul<&Vector> for &Vector {
    type Output = f64;
    fn mul(self, u: &Vector) -> f64 {
        if self.n != u.n {
            panic!("Vector Shape must be equal");
        }
        let mut s: f64 = 0.0;
        for i in 0..self.n {
            s += self.v[i] * u.v[i];
        }
        s
    }
}

impl Mul<&Vector> for Vector {
    type Output = f64;
    fn mul(self, u: &Vector) -> f64 {
        if self.n != u.n {
            panic!("Vector Shape must be equal");
        }
        let mut s: f64 = 0.0;
        for i in 0..self.n {
            s += self.v[i] * u.v[i];
        }
        s
    }
}

impl Mul<f64> for Vector {
    type Output = Vector;
    fn mul(mut self, u: f64) -> Vector {
        self.v = self.v.iter().map(|e| e * u).collect();
        self
    }
}

impl Mul<Vector> for f64 {
    type Output = Vector;
    fn mul(self, u: Vector) -> Vector {
        u * self
    }
}

// sub

impl Sub for Vector {
    type Output = Vector;
    fn sub(self, u: Vector) -> Vector {
        if self.n != u.n {
            panic!("Vector Shape must be equal");
        }
        let mut r: Vec<f64> = vec![0.0; self.n];
        for i in 0..self.n {
            r[i] = self.v[i] - u.v[i];
        }
        Vector { v: r, n: self.n }
    }
}

impl Sub for &Vector {
    type Output = Vector;
    fn sub(self, u: &Vector) -> Vector {
        if self.n != u.n {
            panic!("Vector Shape must be equal");
        }
        let mut r: Vec<f64> = vec![0.0; self.n];
        for i in 0..self.n {
            r[i] = self.v[i] - u.v[i];
        }
        Vector { v: r, n: self.n }
    }
}

impl SubAssign<&Vector> for Vector {
    fn sub_assign(&mut self, rhs: &Self) {
        assert_eq!(self.n, rhs.n, "Vector Shape must be equal");

        for i in 0..self.n {
            self.v[i] -= rhs.v[i];
        }
    }
}

impl SubAssign<Vector> for Vector {
    fn sub_assign(&mut self, rhs: Self) {
        assert_eq!(self.n, rhs.n, "Vector Shape must be equal");

        for i in 0..self.n {
            self.v[i] -= rhs.v[i];
        }
    }
}

// add

impl Add for Vector {
    type Output = Vector;
    fn add(self, u: Vector) -> Vector {
        if self.n != u.n {
            panic!("Vector Shape must be equal");
        }
        let mut r: Vec<f64> = vec![0.0; self.n];
        for i in 0..self.n {
            r[i] = self.v[i] + u.v[i];
        }
        Vector { v: r, n: self.n }
    }
}

impl Add for &Vector {
    type Output = Vector;
    fn add(self, u: &Vector) -> Vector {
        if self.n != u.n {
            panic!("Vector Shape must be equal");
        }
        let mut r: Vec<f64> = vec![0.0; self.n];
        for i in 0..self.n {
            r[i] = self.v[i] + u.v[i];
        }
        Vector { v: r, n: self.n }
    }
}

impl AddAssign<&Vector> for Vector {
    fn add_assign(&mut self, rhs: &Self) {
        assert_eq!(self.n, rhs.n, "Vector Shape must be equal");

        for i in 0..self.n {
            self.v[i] += rhs.v[i];
        }
    }
}

impl AddAssign<Vector> for Vector {
    fn add_assign(&mut self, rhs: Self) {
        assert_eq!(self.n, rhs.n, "Vector Shape must be equal");

        for i in 0..self.n {
            self.v[i] += rhs.v[i];
        }
    }
}


impl Clone for Vector {
    fn clone(&self) -> Vector {
        Vector {
            v: self.v.clone(),
            n: self.n
        }
    }
}

impl Vector {
    
    pub fn l2(&self) -> f64 {
        let mut s: f64 = 0.0;
        for e in self.v.iter() {
            s += e * e;
        }
        s.sqrt()
    }

}