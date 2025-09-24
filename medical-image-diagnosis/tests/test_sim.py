
from src.data.simulate import gen_image
def test_gen_image_shapes():
    img = gen_image(size=32, lesion=True, seed=0)
    assert img.size == (32,32)
