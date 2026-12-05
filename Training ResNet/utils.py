def collate(batch):
    return tuple(zip(*batch))
