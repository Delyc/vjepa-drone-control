def topics_for(names):
    return [
        f"/{name}_tof_driver_node/range"
        for name in names
    ]