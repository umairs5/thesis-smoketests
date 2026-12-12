"""D1 "compander": sensitivity-optimal ADC companding for low-bit RAW input to a frozen DINOv2.

The single operator under test is the compander: the mapping from linear RAW sensor
values to b-bit codes, shaped by the frozen encoder's sensitivity to input intensity.
Everything else (RAW pipeline, DINOv2, feature-MSE and detection metrics) is a fixed
evaluation instrument. The operator is implemented here in a later step.
"""
