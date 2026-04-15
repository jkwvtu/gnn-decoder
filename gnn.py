import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Layer, Dense
import pickle
from sionna.utils.metrics import compute_ber
from time import time
import warnings

from sionna.utils import BinarySource, ebnodb2no
from sionna.mapping import Mapper, Demapper
from sionna.channel import AWGN
from sionna.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder


class MLP(Layer):
    def __init__(self, units, activations, use_bias):
        super().__init__()
        self._num_units = units
        self._activations = activations
        self._use_bias = use_bias

    def build(self, input_shape):
        self._layers = []
        for i, units in enumerate(self._num_units):
            self._layers.append(Dense(units,
                                      self._activations[i],
                                      use_bias=self._use_bias[i]))

    def call(self, inputs):
        outputs = inputs
        for layer in self._layers:
            outputs = layer(outputs)
        return outputs

class GNN_BP(Layer):
    def __init__(self,
                 pcm,
                 num_embed_dims,
                 num_msg_dims,
                 num_hidden_units,
                 num_mlp_layers,
                 num_iter,
                 reduce_op="mean",
                 activation="tanh",
                 output_all_iter=False,
                 clip_llr_to=None,
                 use_attributes=False,
                 node_attribute_dims=0,
                 msg_attribute_dims=0,
                 use_bias=False):

        super().__init__()

        self._pcm = pcm # Parity check matrix
        self._num_cn = pcm.shape[0] # Number of check nodes
        self._num_vn = pcm.shape[1] # Number of variables nodes
        self._num_edges = int(np.sum(pcm)) # Number of edges

        # Array of shape [num_edges, 2]
        # 1st col = CN id, 2nd col = VN id
        # The ith row of this array defines the ith edge.
        self._edges = np.stack(np.where(pcm), axis=1)

        # Create 2D ragged tensor of shape [num_cn,...]
        # cn_edges[i] contains the edge ids for CN i
        cn_edges = []
        for i in range(self._num_cn):
            cn_edges.append(np.where(self._edges[:,0]==i)[0])
        self._cn_edges = tf.ragged.constant(cn_edges)

        # Create 2D ragged tensor of shape [num_vn,...]
        # vn_edges[i] contains the edge ids for VN i
        vn_edges = []
        for i in range(self._num_vn):
            vn_edges.append(np.where(self._edges[:,1]==i)[0])
        self._vn_edges = tf.ragged.constant(vn_edges)

        # Number of dimensions for vertex embeddings
        self._num_embed_dims = num_embed_dims

        # Number of dimensions for messages
        self._num_msg_dims = num_msg_dims

        # Number of hidden units for MLPs computing messages and embeddings
        self._num_hidden_units = num_hidden_units

        # Number of layers for MLPs computing messages and embeddings
        self._num_mlp_layers = num_mlp_layers

        # Number of BP iterations, can be modified
        self._num_iter = num_iter

        # Reduce operation for message aggregation
        self._reduce_op = reduce_op

        # Activation function of the hidden MLP layers
        self._activation = activation

        # if True, the model returns intermediate llrs
        self._output_all_iter = output_all_iter

        # Defines the (internal) LLR clipping value
        self._clip_llr_to = clip_llr_to

        # Actives (trainable) attributes
        self._use_attributes = use_attributes

        # Node /Edge attribute dimensions
        self._node_attribute_dims = node_attribute_dims
        self._msg_attribute_dims = msg_attribute_dims

        # Activate bias of MLP layers
        self._use_bias = use_bias

        # Internal state for initialization
        self._is_built=False

    @property
    def num_iter(self):
        return self._num_iter

    @num_iter.setter # no retracing of graph (=no effect in graph mode)
    def num_iter(self, value):
        self._num_iter = value

    def build(self, input_shape):
        if not self._is_built: # only build once
            self._is_built=True
            # NN to transform input LLR to VN embedding
            self._llr_embed = Dense(self._num_embed_dims,
                                    use_bias=self._use_bias)

            # NN to transform VN embedding to output LLR
            self._llr_inv_embed = Dense(1,
                                        use_bias=self._use_bias)

            # CN embedding update function
            self.update_h_cn = UpdateEmbeddings(self._num_msg_dims,
                                                self._num_hidden_units,
                                                self._num_mlp_layers,
                                                # Flip columns: "from VN to CN"
                                                np.flip(self._edges, 1),
                                                self._cn_edges,
                                                self._reduce_op,
                                                self._activation,
                                                self._use_attributes,
                                                self._node_attribute_dims,
                                                self._msg_attribute_dims,
                                                self._use_bias)

            # VN embedding update function
            self.update_h_vn = UpdateEmbeddings(self._num_msg_dims,
                                                self._num_hidden_units,
                                                self._num_mlp_layers,
                                                self._edges, # "from CN to VN"
                                                self._vn_edges,
                                                self._reduce_op,
                                                self._activation,
                                                self._use_attributes,
                                                self._node_attribute_dims,
                                                self._msg_attribute_dims,
                                                self._use_bias)

    def llr_to_embed(self, llr):
        """Transform LLRs to VN embeddings."""
        return self._llr_embed(tf.expand_dims(llr, -1))

    def embed_to_llr(self, h_vn):
        """Transform VN embeddings to LLRs."""
        return tf.squeeze(self._llr_inv_embed(h_vn), axis=-1)

    def call(self, llr):
        """Run the decoder."""
        batch_size = tf.shape(llr)[0]

        # Initialize vertex embeddings
        if self._clip_llr_to is not None:
            llr = tf.clip_by_value(llr, -self._clip_llr_to, self._clip_llr_to)

        h_vn = self.llr_to_embed(llr)
        h_cn = tf.zeros([batch_size, self._num_cn, self._num_embed_dims])

        # BP iterations
        if self._output_all_iter:
            llr_hat = []
        for i in range(self._num_iter):

            # Update CN embeddings
            h_cn = self.update_h_cn(h_vn, h_cn)

            # Update VNs
            h_vn = self.update_h_vn(h_cn, h_vn)

            if self._output_all_iter:
                llr_hat.append(self.embed_to_llr(h_vn))

        if not self._output_all_iter:
            llr_hat = self.embed_to_llr(h_vn)

        return llr_hat

class UpdateEmbeddings(Layer):
    def __init__(self,
                 num_msg_dims,
                 num_hidden_units,
                 num_mlp_layers,
                 from_to_ind,
                 gather_ind,
                 reduce_op="sum",
                 activation="relu",
                 use_attributes=False,
                 node_attribute_dims=0,
                 msg_attribute_dims=0,
                 use_bias=False):

        super().__init__()
        self._num_msg_dims = num_msg_dims
        self._num_hidden_units = num_hidden_units
        self._num_mlp_layers = num_mlp_layers
        self._from_ind = from_to_ind[:,0]
        self._to_ind = from_to_ind[:,1]
        self._gather_ind = gather_ind
        self._reduce_op = reduce_op
        self._activation = activation
        self._use_attributes = use_attributes
        self._node_attribute_dims = node_attribute_dims
        self._msg_attribute_dims = msg_attribute_dims
        self._use_bias = use_bias

        # add node attributes
        if self._use_attributes:
            num_nodes = self._gather_ind.shape[0]
            num_edges = self._from_ind.shape[0]
            # node attributes
            self._g_node = tf.Variable(tf.zeros((num_nodes,
                                       self._node_attribute_dims),tf.float32),
                                       trainable=True)
            # edge attributes
            self._g_msg = tf.Variable(tf.zeros((num_edges,
                                      self._msg_attribute_dims), tf.float32),
                                      trainable=True)

    def build(self, input_shape):

        num_embed_dims = input_shape[-1]

        # MLP to compute messages
        units = [self._num_hidden_units]*(self._num_mlp_layers-1) + [self._num_msg_dims]
        activations = [self._activation]*(self._num_mlp_layers-1) + [None]
        use_bias = [self._use_bias]*self._num_mlp_layers
        self._msg_mlp = MLP(units, activations, use_bias)

        # MLP to update embeddings from accumulated messages
        units[-1] = num_embed_dims
        self._embed_mlp = MLP(units, activations, use_bias)

    def call(self, h_from, h_to):

        # Concatenate embeddings of the transmitting (from) and receiving (to) vertex for each edge
        features = tf.concat([tf.gather(h_from, self._from_ind, axis=1),
                              tf.gather(h_to, self._to_ind, axis=1)],
                             axis=-1)

        # Add message attribute
        if self._use_attributes:
            attr = tf.tile(tf.expand_dims(self._g_msg, axis=0),
                          [tf.shape(features)[0], 1, 1])
            features = tf.concat((features, attr), axis=-1)


        # Compute messsages for all edges
        messages = self._msg_mlp(features)

        # Reduce messages at each receiving (to) vertex
        # note: bring batch dim to last dim for improved performance
        # with ragged tensors
        messages = tf.transpose(messages, (1,2,0))
        m_ragged = tf.gather(messages, self._gather_ind, axis=0)
        if self._reduce_op=="sum":
            m = tf.reduce_sum(m_ragged, axis=1)
        elif self._reduce_op=="mean":
            m = tf.reduce_mean(m_ragged, axis=1)
        elif self._reduce_op=="max":
            m = tf.reduce_max(m_ragged, axis=1)
        elif self._reduce_op=="min":
            m = tf.reduce_min(m_ragged, axis=1)
        else:
            raise ValueError("unknown reduce operation")
        m = tf.transpose(m, (2,0,1)) # batch-dim back to first dim

        # Add node attribute
        if self._use_attributes:
            # tile to bs dim
            attr = tf.tile(tf.expand_dims(self._g_node, axis=0),
                          [tf.shape(m)[0], 1, 1])
            m = tf.concat((m, attr), axis=-1)

        # Compute new embeddings
        h_to_new = self._embed_mlp(tf.concat([m, h_to], axis=-1))

        return h_to_new

######### Utility functions #########

def save_weights(system, model_path):
    weights = system.get_weights()
    with open(model_path, 'wb') as f:
        pickle.dump(weights, f)

def load_weights(system, model_path):
    with open(model_path, 'rb') as f:
        weights = pickle.load(f)
    system.set_weights(weights)

def train_gnn(model, params):
    warnings.filterwarnings('ignore', '.*Converting sparse IndexedSlices.*', )
    loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    log_dir = params["save_dir"] \
              + params["run_name"] \
              + "_log.txt"

    try:
        os.makedirs(params["save_dir"])
    except FileExistsError:
        pass

    with open(log_dir, 'a') as f:
        f.write("\n----Starting Training----\n")
        f.write(str(params) + "\n")


    @tf.function()
    def train_step(batch_size):

        ebno_db = tf.random.uniform([batch_size, 1],
                                    minval=params["ebno_db_min"],
                                    maxval=params["ebno_db_max"])
        with tf.GradientTape() as tape:
            c, llr_hat = model(batch_size, ebno_db)
            loss_value = 0

            for _, l in enumerate(llr_hat):
                loss_value += loss(c, l)

        weights = model.trainable_weights
        grads = tape.gradient(loss_value, weights)
        optimizer.apply_gradients(zip(grads, weights))
        return c, llr_hat

    optimizer = tf.keras.optimizers.Adam(
                        learning_rate=params["learning_rate"][0])

    iter_total = 0
    time_start = time()

    for idx,_ in enumerate(params["batch_size"]):
        batch_size = tf.constant(params["batch_size"][idx], tf.int32)
        lr = params["learning_rate"][idx]
        train_iter = params["train_iter"][idx]
        optimizer.lr.assign(lr)

        log_str = f"New training parameters - bs: {batch_size}, "\
                  f"lr: {lr}, iters: {train_iter}"
        print(log_str)
        with open(log_dir, 'a') as f:
            f.write(log_str + "\n")

        for it in range(train_iter):
            iter_total += 1
            train_step(batch_size)

            if iter_total%params["eval_train_steps"]==0:
                ebno_db = tf.random.uniform([params["batch_size_eval"], 1],
                                             minval=params["ebno_db_eval"],
                                             maxval=params["ebno_db_eval"])
                c, llr_hat = model(params["batch_size_eval"], ebno_db)
                loss_value = 0
                for l in llr_hat:
                    loss_value += loss(c, l)
                c_hat = tf.cast(tf.greater(llr_hat[-1], 0), tf.float32)
                ber = compute_ber(c, c_hat).numpy()

                duration = time() - time_start
                time_start = time()
                log_str = f"Iteration {iter_total}, " \
                          f"loss = {loss_value.numpy():.3f}, " \
                          f"ber = {ber:.5f}, " \
                          f"duration: {duration:.2f}s"
                print(log_str)
                with open(log_dir, 'a') as f:
                    f.write(log_str +"\n")

            if iter_total%params["save_weights_iter"]==0:
                model_path = params["save_dir"] \
                              + params["run_name"] \
                              + "_" + str(iter_total) + ".npy"
                save_weights(model, model_path)

    model_path = params["save_dir"] + params["run_name"] + "_final.npy"
    save_weights(model, model_path)

class E2EModel(tf.keras.Model):
    def __init__(self, encoder, decoder, k, n, return_infobits=False, es_no=False):
        super().__init__()

        self._n = n
        self._k = k

        self._binary_source = BinarySource()
        self._num_bits_per_symbol = 2
        self._mapper = Mapper("qam", self._num_bits_per_symbol)
        self._demapper = Demapper("app", "qam", self._num_bits_per_symbol)
        self._channel = AWGN()
        self._decoder = decoder
        self._encoder = encoder
        self._return_infobits = return_infobits
        self._es_no = es_no

    @tf.function(jit_compile=True)
    def call(self, batch_size, ebno_db):
        if self._decoder is not None and self._es_no==False:
            no = ebnodb2no(ebno_db, self._num_bits_per_symbol, self._k/self._n)
        else:
            no = ebnodb2no(ebno_db, self._num_bits_per_symbol, 1)

        b = self._binary_source([batch_size, self._k])
        if self._encoder is not None:
            c = self._encoder(b)
        else:
            c = b
        assert self._n==c.shape[-1], "Invalid value of n."

        if self._n%2==1:
            c_pad = tf.concat([c, tf.zeros([batch_size, 1])], axis=1)
        else:
            c_pad = c
        x = self._mapper(c_pad)

        y = self._channel([x, no])
        llr = self._demapper([y, no])

        if self._n%2==1:
            llr = llr[:,:-1]

        if self._decoder is not None:
            llr = self._decoder(llr)

        if self._return_infobits:
            return b, llr
        else:
            return c, llr

def export_pgf(ber_plot, col_names):
    s = "snr, \t"
    for idx, var_name in enumerate(col_names):
        s += var_name + ", \t"
    s += "\n"

    for idx_snr,snr in enumerate(ber_plot._snrs[0]):
        s += f"{snr:.3f},\t"
        for idx_dec, _ in enumerate(col_names):
            s += f"{ber_plot._bers[idx_dec][idx_snr].numpy():.6E},\t"
        s += "\n"
    print(s)

def generate_pruned_pcm_5g(decoder, n, verbose=True):
    enc = decoder._encoder

    pos_tx = np.ones(n)

    pos_punc = np.concatenate([np.zeros([2*enc.z]),pos_tx], axis=0)

    k_short = enc.k_ldpc - enc.k
    num_punc_bits = ((enc.n_ldpc - k_short) - enc.n - 2*enc.z)
    pos_punc2 = np.concatenate(
               [pos_punc, np.zeros([num_punc_bits - decoder._nb_pruned_nodes])])

    pos_info = pos_punc2[0:enc.k]

    num_par_bits = (enc.n_ldpc-k_short-enc.k-decoder._nb_pruned_nodes)
    pos_parity = pos_punc2[enc.k:enc.k+num_par_bits]
    pos_short = 2 * np.ones([k_short]) # "2" indicates shortened position

    rm_pattern = np.concatenate([pos_info, pos_short, pos_parity], axis=0)

    pcm_pruned = np.copy(decoder.pcm.todense())
    idx_short = np.where(rm_pattern==2)
    idx_pruned = np.setdiff1d(np.arange(pcm_pruned.shape[1]), idx_short)
    pcm_pruned = pcm_pruned[:,idx_pruned]
    num_shortened = np.size(idx_short)

    if verbose:
        print("using bg: ", enc._bg)
        print("# information bits:", enc.k)
        print("CW length after rate-matching:", n)
        print("CW length without rm (incl. first 2*Z info bits):",
                                    pcm_pruned.shape[1])
        print("# punctured bits:", num_punc_bits)
        print("# pruned nodes:", decoder._nb_pruned_nodes)
        print("# parity bits", num_par_bits)
        print("# shortened bits", num_shortened)
        print("pruned pcm dimension:", pcm_pruned.shape)
    return pcm_pruned, rm_pattern[idx_pruned]

class LDPC5GGNN(GNN_BP):
    def __init__(self,
                 encoder,
                 num_embed_dims,
                 num_msg_dims,
                 num_hidden_units,
                 num_mlp_layers,
                 num_iter,
                 reduce_op="mean",
                 activation="tanh",
                 output_all_iter=False,
                 clip_llr_to=None,
                 use_attributes=False,
                 node_attribute_dims=0,
                 msg_attribute_dims=0,
                 return_infobits=False,
                 use_bias=True,
                 **kwargs):

        self._encoder = encoder
        self._return_infobits = return_infobits
        self._llr_max = 20

        decoder = LDPC5GDecoder(encoder, prune_pcm=True)

        self._n_pruned = decoder._n_pruned
        self._num_pruned_nodes = decoder._nb_pruned_nodes
        self._pcm, self._rm_pattern = generate_pruned_pcm_5g(decoder,
                                                             encoder.n,
                                                             verbose=False)
        gather_ind = encoder.n * np.ones(np.size(self._rm_pattern))
        gather_ind_inv = np.zeros(np.size(np.where(self._rm_pattern==1)))
        for idx, pos in enumerate(np.where(self._rm_pattern==1)[0]):
            gather_ind[pos] = idx
            gather_ind_inv[idx] = pos

        self._rm_ind = tf.constant(gather_ind, tf.int32)
        self._rm_inv_ind = tf.constant(gather_ind_inv, tf.int32)


        super().__init__(self._pcm,
                         num_embed_dims,
                         num_msg_dims,
                         num_hidden_units,
                         num_mlp_layers,
                         num_iter,
                         reduce_op,
                         activation,
                         output_all_iter,
                         clip_llr_to,
                         use_attributes,
                         node_attribute_dims,
                         msg_attribute_dims,
                         use_bias,
                         **kwargs)


    @property
    def llr_max(self):
        return self._llr_max

    @property
    def encoder(self):
        return self._encoder

    def build(self, input_shape):
        super().build(input_shape)

    def call(self, inputs):
        llr_ch = tf.cast(inputs, tf.float32)
        batch_size = tf.shape(inputs)[0]

        llr_in = tf.concat([llr_ch, tf.zeros([batch_size, 1], tf.float32)],
                           axis=1)
        llr_rm = tf.gather(llr_in, self._rm_ind, axis=1)

        x_hat_dec = super().call(llr_rm)

        if not self._output_all_iter:
            x_hat_list = [x_hat_dec]
        else:
            x_hat_list = x_hat_dec

        u_out = []
        x_out =[]

        for idx,x_hat in enumerate(x_hat_list):
            if self._return_infobits:
                u_hat = tf.slice(x_hat, [0,0], [batch_size, self.encoder.k])
                u_out.append(u_hat)

            else:
                x_short = tf.gather(x_hat, self._rm_inv_ind, axis=1)
                x_out.append(x_short)

        if not self._output_all_iter:
            if self._return_infobits:
                return u_out[-1]
            else:
                return x_out[-1]

        if self._return_infobits:
            return u_out
        else:
            return x_out
