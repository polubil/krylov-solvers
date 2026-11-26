pub mod sparse_matrix;
pub mod vector;
pub mod solution;

pub trait FromFile {
    fn from_files(dir_with_files: String) -> Result<Self, Box<dyn std::error::Error>> where Self: Sized;
}