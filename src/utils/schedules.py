def linear_schedule(start, end, progress):
    progress = min(max(progress, 0.0), 1.0)
    return start + progress * (end - start)


class EpsilonScheduler:
    def __init__(self, start=1.0, end=0.05, decay_episodes=500):
        self.start = start
        self.end = end
        self.decay_episodes = decay_episodes

    def value(self, episode):
        return linear_schedule(self.start, self.end, episode / max(1, self.decay_episodes))


class BetaScheduler:
    def __init__(self, start=0.4, end=1.0, anneal_episodes=1000):
        self.start = start
        self.end = end
        self.anneal_episodes = anneal_episodes

    def value(self, episode):
        return linear_schedule(self.start, self.end, episode / max(1, self.anneal_episodes))
