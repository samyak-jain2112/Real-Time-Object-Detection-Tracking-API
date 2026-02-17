from detector import Detection

class Test():
    def __init__(self, config):
        self.detector = Detection(config)

    def run(self):
        self.detector.run()

if __name__ == "__main__":
    config = {
        "device" : "cuda:0", #cpu
        "source" : 0, 
        "vid_stride" : 10,
        "visualize" : True,
        "track" : True,
        "person_only" : False
    }

    test = Test(config)
    test.run()
    