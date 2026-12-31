"""model-vs-human: 17 sets of distorted and cue-conflict photos.

Geirhos et al. (2021), Partial success in closing the gap between human
and machine vision, NeurIPS. 18,080 photos of 16 categories, and the
85,120 trials of the people who classified them (mvh_people.csv; the
column 'row' is the photo of each trial).
"""
from data.behavioral import BehavioralDataset, read_rows

PEOPLE = 'mvh_people.csv'


class ModelVsHumanStimulusSet(BehavioralDataset):
    NAME = 'ModelVsHuman'
    FOLDER = 'mvh'
    EXTRA = (PEOPLE,)

    def people(self) -> dict:
        """Each trial's subject, subset, response and photo row."""
        table = read_rows(self.path(PEOPLE))
        return {'subject': table['subj'].tolist(),
                'subset': table['subset'].tolist(),
                'response': table['object_response'].tolist(),
                'row': table['row'].astype(int).tolist()}
