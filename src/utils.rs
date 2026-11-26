pub trait FromFile {
    fn from_files(dir_with_files: String) -> Result<SparseMatrix, Box<dyn std::error::Error>>;
}