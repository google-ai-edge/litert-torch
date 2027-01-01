"""Unit tests for Marian model extension."""

from absl.testing import absltest as googletest
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core.text2text import seq2seq_model
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext.marian import extension as _  # Registers MarianExtension
from litert_torch.generative.export_hf.model_ext.marian import marian
import torch
import transformers


class MarianTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self.config = transformers.MarianConfig(
        vocab_size=1000,
        d_model=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    self.hf_model = transformers.MarianMTModel(self.config).eval()
    self.marian = marian.Marian.__new__(marian.Marian)
    self.marian._model = self.hf_model
    self.marian.export_config = None
    self.decoder = marian.MarianDecoder(self.hf_model).eval()

  def test_decoder_matches_hf_logits(self):
    seq_len, num_tokens = 16, 8

    enc_states = torch.randn(1, seq_len, self.config.d_model)
    enc_mask = torch.ones(1, seq_len, dtype=torch.int32)
    input_ids = torch.randint(
        0, self.config.vocab_size, (1, num_tokens), dtype=torch.int32
    )
    causal_mask = seq2seq_model.get_causal_mask(num_tokens)

    with torch.no_grad():
      stateless_output = self.decoder(
          enc_states, enc_mask, input_ids, causal_mask
      )
      ref = self.hf_model(
          decoder_input_ids=input_ids.long(),
          encoder_outputs=(enc_states,),
          attention_mask=enc_mask.long(),
      )
    torch.testing.assert_close(
        stateless_output["logits"], ref.logits, atol=1e-4, rtol=1e-4
    )

  def test_sample_input_shapes(self):
    enc_output = torch.zeros(1, 32, self.config.d_model)

    dec_inputs = self.marian.get_decoder_sample_input(enc_output, 8)
    self.assertEqual(dec_inputs["input_ids"].shape, (1, 8))
    self.assertEqual(dec_inputs["causal_mask"].shape, (1, 1, 8, 8))
    self.assertNotIn("kv_cache", dec_inputs)

    dec_inputs_1 = self.marian.get_decoder_sample_input(
        enc_output, 1, stateful=True
    )
    self.assertEqual(dec_inputs_1["input_ids"].shape, (1, 1))
    self.assertIn("kv_cache", dec_inputs_1)
    self.assertIn("step", dec_inputs_1)
    self.assertNotIn("causal_mask", dec_inputs_1)

  def test_seq_len_validation(self):
    model = marian.Marian.__new__(marian.Marian)
    model._model = self.hf_model
    model.export_config = None
    with self.assertRaises(ValueError):
      model.get_encoder_sample_input(self.config.max_position_embeddings + 1)

  def test_extension_resolves_and_validates(self):
    ext = extension.get_model_extension("marian")
    self.assertIsNotNone(ext)

    cfg = exportable_module_config.ExportableModuleConfig(
        model="marian", task="seq2seq", prefill_lengths=[64]
    )
    updated = ext.update_export_config(cfg, self.config)
    self.assertIs(updated, cfg)

    bad_cfg = exportable_module_config.ExportableModuleConfig(
        model="marian", task="seq2seq", prefill_lengths=[256], max_output_len=32
    )
    with self.assertRaises(ValueError):
      ext.update_export_config(bad_cfg, self.config)

  def test_stateful_matches_stateless(self):
    enc_out = torch.zeros(1, 8, self.config.d_model)
    enc_mask = torch.ones(1, 8, dtype=torch.int32)
    tokens = torch.zeros((1, 8), dtype=torch.int32)

    cond = torch.tril(torch.ones((8, 8), dtype=torch.bool))
    causal_mask = torch.where(cond, 0.0, -torch.inf).to(torch.float32)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

    stateless_output = self.decoder(
        encoder_hidden_states=enc_out,
        encoder_attention_mask=enc_mask,
        input_ids=tokens,
        causal_mask=causal_mask,
    )["logits"]

    inputs = self.marian.get_decoder_sample_input(enc_out, 1, stateful=True)

    kv = inputs["kv_cache"]
    for i in range(8):
      stateful_output = self.decoder(
          encoder_hidden_states=enc_out,
          encoder_attention_mask=enc_mask,
          input_ids=tokens[:, i : i + 1],
          step=torch.tensor([i], dtype=torch.int32),
          kv_cache=kv,
      )
      kv = stateful_output["kv_cache"]
      torch.testing.assert_close(
          stateful_output["logits"][0, 0],
          stateless_output[0, i],
          atol=1e-4,
          rtol=1e-4,
          msg=f"Logits mismatch at step {i}",
      )

  def test_stateful_logits_match_hf_generate(self):
    seq_len, max_new_tokens = 16, 8

    src_ids = torch.randint(
        0, self.config.vocab_size, (1, seq_len), dtype=torch.long
    )
    src_mask = torch.ones(1, seq_len, dtype=torch.long)
    with torch.no_grad():
      enc_out = self.hf_model.get_encoder()(
          input_ids=src_ids, attention_mask=src_mask
      ).last_hidden_state
      ref_tokens = self.hf_model.generate(
          input_ids=src_ids,
          attention_mask=src_mask,
          max_new_tokens=max_new_tokens,
          do_sample=False,
          num_beams=1,
      )[0]

    enc_mask = src_mask.to(torch.int32)
    inputs = self.marian.get_decoder_sample_input(enc_out, 1, stateful=True)
    kv = inputs["kv_cache"]

    past = None
    with torch.no_grad():
      for step in range(len(ref_tokens) - 1):
        token = ref_tokens[step].item()

        ref = self.hf_model(
            decoder_input_ids=torch.tensor([[token]]),
            encoder_outputs=(enc_out,),
            attention_mask=src_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = ref.past_key_values

        stateful_output = self.decoder(
            encoder_hidden_states=enc_out,
            encoder_attention_mask=enc_mask,
            input_ids=torch.tensor([[token]], dtype=torch.int32),
            step=torch.tensor([step], dtype=torch.int32),
            kv_cache=kv,
        )
        kv = stateful_output["kv_cache"]

        self.assertEqual(stateful_output["next_step"].item(), step + 1)
        torch.testing.assert_close(
            stateful_output["logits"][0, 0],
            ref.logits[0, 0],
            atol=1e-4,
            rtol=1e-4,
            msg=f"Logits mismatch at step {step}",
        )


if __name__ == "__main__":
  googletest.main()
