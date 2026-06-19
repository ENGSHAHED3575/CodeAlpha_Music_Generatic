from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, Activation
from tensorflow.keras.callbacks import ModelCheckpoint
from preprocess import get_notes, prepare_sequences
import os

def create_network(network_input, n_vocab):
    model = Sequential()
    model.add(LSTM(512, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(512, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(256))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    return model

def train_network():
    if not os.path.exists('data'):
        os.makedirs('data')
        
    notes = get_notes()
    if len(notes) == 0:
        print("❌ خطأ: لم يتم العثور على أي نغمات! تأكد من وضع ملفات .mid داخل مجلد midi_songs")
        return
        
    n_vocab = len(set(notes))

    network_input, network_output = prepare_sequences(notes, n_vocab)
    model = create_network(network_input, n_vocab)

    checkpoint = ModelCheckpoint(
        "weights-improvement-{epoch:02d}-{loss:.4f}.keras",
        monitor='loss',
        verbose=1,
        save_best_only=True,
        mode='min'
    )
    callbacks_list = [checkpoint]

    print("🚀 بدء تدريب النموذج... يرجى الانتظار")
    model.fit(network_input, network_output, epochs=30, batch_size=64, callbacks=callbacks_list)
    print("✨ تم الانتهاء من التدريب بنجاح وحفظ الأوزان!")

if __name__ == '__main__':
    train_network()