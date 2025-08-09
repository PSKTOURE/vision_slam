# init file in utils folder
import os
# Helper function to get absolute paths
def get_abs_path(relative_path):
    base_path = os.path.dirname(os.path.abspath("../src"))
    return os.path.join(base_path, relative_path)