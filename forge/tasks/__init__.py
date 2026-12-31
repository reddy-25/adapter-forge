"""One `Task` per adapter: how to load its examples, prompt the model and score the outputs.

Training, evaluation, sweeps and promotion only talk to this interface, so adding an adapter means adding a task.
"""
