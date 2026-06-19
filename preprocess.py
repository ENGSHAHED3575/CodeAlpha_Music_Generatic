import glob
from music21 import converter, instrument, note, chord
import pickle
import numpy as np
from tensorflow.keras.utils import to_categorical

def get_notes():
    notes = []
    for file in glob.glob("midi_songs/*.mid"):
        try:
            midi = converter.parse(file)
            print(f"Reading: {file}")
            s2 = instrument.partitionByInstrument(midi)
            if s2:
                notes_to_parse = s2.parts[0].recurse() 
            else:
                notes_to_parse = midi.recurse()

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
        except Exception as e:
            print(f"Error reading {file}: {e}")

    with open('data/notes', 'wb') as filepath:
        pickle.dump(notes, filepath)

    return notes

def prepare_sequences(notes, n_vocab):
    sequence_length = 100
    pitchnames = sorted(set(item for item in notes))
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

    network_input = []
    network_output = []

    for i in range(0, len(notes) - sequence_length, 1):
        sequence_in = notes[i:i + sequence_length]
        sequence_out = notes[i + sequence_length]
        network_input.append([note_to_int[char] for char in sequence_in])
        network_output.append(note_to_int[sequence_out])

    n_patterns = len(network_input)
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    network_input = network_input / float(n_vocab)
    network_output = to_categorical(network_output)

    return (network_input, network_output)