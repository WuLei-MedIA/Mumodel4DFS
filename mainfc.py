
import tensorflow as tf
from tensorflow.keras import layers, Model


def extract_features(images, model):
    features = model(images)  # (batch, H, W, C)
    features = layers.GlobalAveragePooling2D()(features)  # (batch, C)
    return features


def featureMap(input_feature,output_feature, name_prefix):
    PS_layer = tf.keras.layers.Dense(output_feature,
                                     activation=None,
                                     # kernel_regularizer=regularizers.l2(reg_weight),
                                     name=name_prefix+"_PSlayer")(input_feature)
    PS_layer = tf.keras.layers.BatchNormalization()(PS_layer)
    return PS_layer



class DCCA(Model):
    def __init__(self, output_dim):
        super(DCCA, self).__init__()
        self.branch1 = layers.Dense(output_dim, activation='relu')
        self.branch2 = layers.Dense(output_dim, activation='relu')

    def call(self, inputs):
        x1, x2 = inputs
        z1 = self.branch1(x1)
        z2 = self.branch2(x2)
        return z1, z2

    def correlation_loss(self, z1, z2):
        z1_mean = tf.reduce_mean(z1, axis=0)
        z2_mean = tf.reduce_mean(z2, axis=0)
        z1_centered = z1 - z1_mean
        z2_centered = z2 - z2_mean
        cov = tf.reduce_mean(z1_centered * z2_centered)
        var1 = tf.reduce_mean(tf.square(z1_centered))
        var2 = tf.reduce_mean(tf.square(z2_centered))
        corr = cov / tf.sqrt(var1 * var2 + 1e-8)
        return -corr



def cox_loss(y_true, y_pred):
    event = y_true[:, 0]
    stime = y_true[:, 1]
    y_pred = tf.squeeze(y_pred)

    idx = tf.argsort(stime, direction='DESCENDING')
    event = tf.gather(event, idx)
    stime = tf.gather(stime, idx)
    y_pred = tf.gather(y_pred, idx)

    exp_pred = tf.exp(y_pred)
    cumsum_exp_pred = tf.cumsum(exp_pred, reverse=True)
    log_risk = y_pred - tf.math.log(cumsum_exp_pred + 1e-8)
    loss = -tf.reduce_sum(event * log_risk) / tf.reduce_sum(event)
    return loss


def safe_normalize(x):
    x_min = tf.reduce_min(x, axis=0)
    c = tf.zeros_like(x_min)
    norm = tf.where(x_min < 0, -x_min, c)
    return x + norm

def logsumexp_masked(risk_scores, mask, axis, keepdims):
    risk_scores.shape.assert_same_rank(mask.shape)
    with tf.name_scope('logsumexp_masked'):
        mask_f = tf.cast(mask, risk_scores.dtype)
        risk_scores_masked = tf.math.multiply(risk_scores, mask_f)
        amax = tf.reduce_max(risk_scores_masked, axis=axis, keepdims=True)
        risk_scores_shift = risk_scores_masked - amax
        exp_masked = tf.math.multiply(tf.exp(risk_scores_shift), mask_f)
        exp_sum = tf.reduce_sum(exp_masked, axis=axis, keepdims=True)
        output = amax + tf.math.log(exp_sum)
        if not keepdims:
            output = tf.squeeze(output, axis=axis)
        return output


class CoxPHLoss(tf.keras.losses.Loss):
    def __init__(self):
        super().__init__()
    def call(self, y_true, y_pred):
        event, riskset = y_true
        predictions = y_pred
        pred_shape = predictions.shape
        if pred_shape.ndims != 2:
            raise ValueError("Rank mismatch: Rank of predictions (received %s) should be 2." % pred_shape.ndims)
        if pred_shape[1] is None:
            raise ValueError("Last dimension of predictions must be known.")
        if pred_shape[1] != 1:
            raise ValueError("Dimension mismatch: Last dimension of predictions (received %s) must be 1." % pred_shape[1])
        if event.shape.ndims != pred_shape.ndims:
            raise ValueError("Rank mismatch: Rank of predictions (received %s) should "
                             "equal rank of event (received %s)" % (pred_shape.ndims, event.shape.ndims))
        if riskset.shape.ndims != 2:
            raise ValueError("Rank mismatch: Rank of riskset (received %s) should be 2." % riskset.shape.ndims)
        event = tf.cast(event, predictions.dtype)
        predictions = safe_normalize(predictions)
        with tf.name_scope("assertions"):
            assertions = (tf.debugging.assert_less_equal(event, 1.),
                          tf.debugging.assert_greater_equal(event, 0.),
                          tf.debugging.assert_type(riskset, tf.bool) )
        pred_t = tf.transpose(predictions)
        rr = logsumexp_masked(pred_t, riskset, axis=1, keepdims=True)
        assert rr.shape.as_list() == predictions.shape.as_list()
        losses = tf.math.multiply(event, rr - predictions)
        return losses


class CindexMetric:
    def reset_states(self):
        self._data = {'label_time': [], "label_event": [], "prediction": []}
    def update_state(self, y_true, y_pred):
        self._data['label_time'].append(y_true['label_time'].numpy())
        self._data['label_event'].append(y_true['label_event'].numpy())
        self._data['prediction'].append(tf.squeeze(y_pred).numpy())
    def result(self):
        data = {}
        for k, v in self._data.items():
            data[k] = np.concatenate(v)
        results = concordance_index_censored( data["label_event"] == 1,
                                              data["label_time"],
                                              data["prediction"])
        result_data = {}
        names = ("cindex", "concordant", "discordant", "tied_risk")
        for k, v in zip(names, results):
            result_data[k] = v
        return result_data
