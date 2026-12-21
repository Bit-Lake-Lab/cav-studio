//! Named f32 tensors and their safetensors form, shared by the weights and
//! the optimizer states.

use std::collections::{BTreeMap, HashMap};

use safetensors::tensor::{Dtype, SafeTensors, TensorView};

use crate::{Result, invalid};

/// name → (shape, row-major values).
pub(crate) type TensorMap = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub(crate) fn to_safetensors(
    map: &TensorMap,
    metadata: Option<HashMap<String, String>>,
) -> Vec<u8> {
    let bytes: Vec<(&str, &[usize], Vec<u8>)> = map
        .iter()
        .map(|(name, (shape, data))| {
            let mut b = Vec::with_capacity(data.len() * 4);
            for x in data {
                b.extend_from_slice(&x.to_le_bytes());
            }
            (name.as_str(), shape.as_slice(), b)
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = bytes
        .iter()
        .map(|(name, shape, b)| {
            let view = TensorView::new(Dtype::F32, shape.to_vec(), b)
                .expect("the byte length always matches the shape");
            (*name, view)
        })
        .collect();
    safetensors::serialize(views, metadata).expect("valid f32 tensors always serialize")
}

pub(crate) fn from_safetensors(bytes: &[u8]) -> Result<(TensorMap, HashMap<String, String>)> {
    let (_, meta) = SafeTensors::read_metadata(bytes)?;
    let metadata = meta.metadata().clone().unwrap_or_default();
    let st = SafeTensors::deserialize(bytes)?;
    let mut map = TensorMap::new();
    for (name, view) in st.tensors() {
        if view.dtype() != Dtype::F32 {
            return Err(invalid(format!(
                "tensor {name} is {:?}; only F32 is supported",
                view.dtype()
            )));
        }
        let data: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        map.insert(name, (view.shape().to_vec(), data));
    }
    Ok((map, metadata))
}
