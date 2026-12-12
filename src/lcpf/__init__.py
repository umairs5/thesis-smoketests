"""D2 "lcpf": Lens-Consistent Position Fields for fisheye images in a frozen Qwen2.5-VL-3B.

The single operator under test is the position field: the 2-D positions assigned to
vision tokens, made consistent with the fisheye lens geometry instead of the pixel
grid. The model weights stay frozen; the benchmark, prompts and scoring are a fixed
evaluation instrument. The operator is implemented here in a later step.
"""
