
import tensorflow as tf
from tensorflow.keras import Model
from sionna.fec.ldpc import LDPCBPDecoder
from sionna.fec.utils import GaussianPriorSource
from sionna.utils import ebnodb2no
from sionna.utils.metrics import BitwiseMutualInformation
from sionna.utils import ebnodb2no, hard_decisions
from sionna.utils.metrics import compute_ber
from gnn import *

class WeightedBP(tf.keras.Model):
    def __init__(self, pcm, num_iter=5):
        super().__init__()
        print("Note that WBP requires Sionna > v0.11.")
        self.decoder = LDPCBPDecoder(pcm,
                                     num_iter=1,
                                     stateful=True,
                                     hard_out=False,

                                     cn_type="boxplus",
                                     trainable=True)

        self._llr_source = GaussianPriorSource()
        self._num_iter = num_iter

        self._n = pcm.shape[1]
        self._coderate = 1 - pcm.shape[0]/pcm.shape[1]
        self._bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def call(self, batch_size, ebno_db):
        noise_var = ebnodb2no(ebno_db,
                              num_bits_per_symbol=2, # QPSK
                              coderate=self._coderate)

        c = tf.zeros([batch_size, self._n])

        llr = self._llr_source([[batch_size, self._n], noise_var])

        loss = 0
        msg_vn = None
        for _ in range(self._num_iter):
            c_hat, msg_vn = self.decoder((llr, msg_vn))
            loss += self._bce(c, c_hat)

        loss /= self._num_iter

        return c, c_hat, loss

    def train_wbp(self, train_param):
        assert len(train_param["wbp_batch_size"])==\
               len(train_param["wbp_train_iter"]),\
               "wbp_batch_size must have same lengths as wbp_train_iter."
        assert len(train_param["wbp_batch_size"])==\
               len(train_param["wbp_learning_rate"]),\
                "wbp_batch_size must have same lengths as wbp_learning_rate."
        assert len(train_param["wbp_batch_size"])==\
               len(train_param["wbp_ebno_train"]),\
               "wbp_batch_size must have same lengths as wbp_ebno_train."

        bmi = BitwiseMutualInformation()

        optimizer = tf.keras.optimizers.Adam(
                                        train_param["wbp_learning_rate"][0])

        for idx, batch_size in enumerate(train_param["wbp_batch_size"]):
            optimizer.learning_rate = train_param["wbp_learning_rate"][idx]

            for it in range(train_param["wbp_train_iter"][idx]):
                with tf.GradientTape() as tape:
                    b, llr, loss = self(batch_size,
                                        train_param["wbp_ebno_train"][idx])

                grads = tape.gradient(loss, self.trainable_variables)
                grads = tf.clip_by_value(grads,
                                         -train_param["wbp_clip_value_grad"],
                                         train_param["wbp_clip_value_grad"],
                                         name=None)
                optimizer.apply_gradients(zip(grads, self.trainable_weights))

                if it%50==0:
                    b, llr, loss = self(train_param["wbp_batch_size_val"],
                                        train_param["wbp_ebno_val"])
                    b_hat = hard_decisions(llr) # hard decided LLRs first
                    ber = compute_ber(b, b_hat)
                    mi = bmi(b, llr).numpy()
                    l = loss.numpy()
                    print(f"Iter: {it} loss: {l:3f} ber: {ber:.6f} "\
                          f"bmi: {mi:.3f}".format())
                    bmi.reset_states()


def evaluate_wbp(params, pcm, encoder, ebno_dbs, ber_plot):
    model_wbp = WeightedBP(pcm=pcm, num_iter=10)

    model_wbp.train_wbp(params)

    bp_decoder_wbp = LDPCBPDecoder(pcm,
                                   num_iter=20,
                                   hard_out=False,
                                   trainable=True)

    bp_decoder_wbp.set_weights(model_wbp.decoder.get_weights())
    e2e_wbp = E2EModel(encoder, bp_decoder_wbp, params["k"], params["n"])

    ber_plot.simulate(e2e_wbp,
                     ebno_dbs=ebno_dbs,
                     batch_size=params["mc_batch_size"],
                     num_target_block_errors=params["num_target_block_errors"],
                     legend=f"Weighted BP {bp_decoder_wbp._num_iter.numpy()} iter.",
                     soft_estimates=True,
                     max_mc_iter=params["mc_iters"],
                     forward_keyboard_interrupt=False,
                     show_fig=False);
