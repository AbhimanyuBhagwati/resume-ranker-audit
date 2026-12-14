//! Memory-mapped matrix files: 16-byte header (magic, rows, dim) then raw row-major values.
use anyhow::{ensure, Result};
use std::{
    fs::File,
    io::{BufWriter, Write},
    marker::PhantomData,
    path::Path,
};
const MAGIC: u32 = 0x5645_4331;

pub trait Pod: Copy + 'static {}
impl Pod for f32 {}
impl Pod for i8 {}
impl Pod for u64 {}
fn bytes<T: Pod>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

pub fn write<T: Pod>(path: &Path, dim: usize, data: &[T]) -> Result<()> {
    ensure!(dim > 0 && data.len() % dim == 0, "bad shape");
    let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
    w.write_all(&MAGIC.to_le_bytes())?;
    w.write_all(&(std::mem::size_of::<T>() as u32).to_le_bytes())?;
    w.write_all(&((data.len() / dim) as u32).to_le_bytes())?;
    w.write_all(&(dim as u32).to_le_bytes())?;
    w.write_all(bytes(data))?;
    w.flush()?;
    Ok(())
}
pub struct VecFile<T> {
    map: memmap2::Mmap,
    pub rows: usize,
    pub dim: usize,
    _t: PhantomData<T>,
}
impl<T: Pod> VecFile<T> {
    pub fn open(path: &Path) -> Result<Self> {
        let map = unsafe { memmap2::Mmap::map(&File::open(path)?)? };
        let u = |i: usize| u32::from_le_bytes(map[i..i + 4].try_into().unwrap()) as usize;
        ensure!(
            map.len() >= 16 && u(0) == MAGIC as usize && u(4) == std::mem::size_of::<T>(),
            "not a matching vector file"
        );
        let (rows, dim) = (u(8), u(12));
        ensure!(map.len() == 16 + rows * dim * std::mem::size_of::<T>(), "truncated vector file");
        Ok(Self { map, rows, dim, _t: PhantomData })
    }
    pub fn all(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.map[16..].as_ptr() as *const T, self.rows * self.dim) }
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[T] {
        &self.all()[i * self.dim..(i + 1) * self.dim]
    }
}
