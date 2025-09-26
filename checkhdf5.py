import h5py

file_path = '/zwm/QueST-main/data/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5'

with h5py.File(file_path, 'r') as hdf:
    def print_structure(name, obj):
        if name.startswith('data/'):
            if isinstance(obj, h5py.Group):
                print(f"组: {name}")
            elif isinstance(obj, h5py.Dataset):
                print(f"数据集: {name}, 数据类型: {obj.dtype}, 数据形状: {obj.shape}")
    hdf.visititems(print_structure)

