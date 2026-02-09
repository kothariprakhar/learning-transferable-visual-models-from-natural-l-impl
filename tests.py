import unittest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import MagicMock, patch

# Assuming the user code is available in the namespace or imported.
# We will mock the dependencies where necessary to isolate the logic tests.

class TestCLIPImplementation(unittest.TestCase):
    
    def setUp(self):
        self.batch_size = 4
        self.image_size = 128
        self.seq_length = 32
        self.image_emb_dim = 2048
        self.text_emb_dim = 768
        self.proj_dim = 256
        self.device = torch.device('cpu')

    def test_projection_head_shapes(self):
        """Test if ProjectionHead outputs the correct shape and handles residual connection."""
        # Import classes locally if needed, or assume they are in scope
        # from user_code import ProjectionHead
        
        head = ProjectionHead(self.image_emb_dim, self.proj_dim).to(self.device)
        dummy_input = torch.randn(self.batch_size, self.image_emb_dim).to(self.device)
        output = head(dummy_input)
        
        self.assertEqual(output.shape, (self.batch_size, self.proj_dim))
        
        # Check if output is not NaN
        self.assertFalse(torch.isnan(output).any())

    @patch('torchvision.models.resnet50')
    @patch('transformers.DistilBertModel')
    def test_clip_model_forward(self, mock_bert, mock_resnet):
        """Test the full CLIPModel forward pass with mocked backbones."""
        
        # --- Mock Image Encoder ---
        # Create a mock ResNet that outputs (Batch, 2048)
        mock_resnet_instance = MagicMock()
        mock_resnet_instance.fc = nn.Identity()
        mock_resnet_instance.return_value = torch.randn(self.batch_size, self.image_emb_dim)
        mock_resnet.return_value = mock_resnet_instance

        # --- Mock Text Encoder ---
        # Create a mock BERT that outputs last_hidden_state
        mock_bert_instance = MagicMock()
        # Output structure matches transformers: (last_hidden_state, ...)
        mock_bert_output = MagicMock()
        mock_bert_output.last_hidden_state = torch.randn(self.batch_size, self.seq_length, self.text_emb_dim)
        mock_bert_instance.return_value = mock_bert_output
        mock_bert.from_pretrained.return_value = mock_bert_instance
        
        # Instantiate Model
        model = CLIPModel(self.image_emb_dim, self.text_emb_dim, self.proj_dim).to(self.device)
        
        # Create Dummy Inputs
        dummy_images = torch.randn(self.batch_size, 3, self.image_size, self.image_size).to(self.device)
        dummy_input_ids = torch.randint(0, 1000, (self.batch_size, self.seq_length)).to(self.device)
        dummy_mask = torch.ones((self.batch_size, self.seq_length)).to(self.device)
        
        # Forward Pass
        img_embeds, text_embeds = model(dummy_images, dummy_input_ids, dummy_mask)
        
        # Check Output Shapes
        self.assertEqual(img_embeds.shape, (self.batch_size, self.proj_dim))
        self.assertEqual(text_embeds.shape, (self.batch_size, self.proj_dim))
        
        # Check Normalization (L2 norm should be approx 1.0)
        img_norm = torch.norm(img_embeds, p=2, dim=-1)
        text_norm = torch.norm(text_embeds, p=2, dim=-1)
        
        self.assertTrue(torch.allclose(img_norm, torch.ones_like(img_norm), atol=1e-5))
        self.assertTrue(torch.allclose(text_norm, torch.ones_like(text_norm), atol=1e-5))

    def test_contrastive_loss(self):
        """Test the symmetric contrastive loss calculation."""
        # Mock embeddings for a batch of 2
        # Case 1: Perfect alignment. Image i matches Text i perfectly.
        # We manually construct embeddings to control dot products.
        
        # Orthogonal vectors for distinct items
        vec1 = torch.tensor([1.0, 0.0])
        vec2 = torch.tensor([0.0, 1.0])
        
        img_embeds = torch.stack([vec1, vec2]) # Shape (2, 2)
        text_embeds = torch.stack([vec1, vec2]) # Shape (2, 2)
        
        # Logit scale (temperature). If high, logits are high, softmax is sharp.
        logit_scale = torch.tensor(np.log(10.0))
        
        loss = contrastive_loss(img_embeds, text_embeds, logit_scale)
        
        # The logits matrix will look like:
        # [[1*1, 1*0], [0*1, 0*1]] * 10 -> [[10, 0], [0, 10]]
        # Targets are [0, 1]
        # Cross Entropy should be low.
        self.assertTrue(loss.item() < 1.0, "Loss should be low for perfectly aligned embeddings")

    @patch('torchvision.models.resnet50')
    @patch('transformers.DistilBertModel')
    def test_gradient_flow(self, mock_bert, mock_resnet):
        """Ensure gradients propagate through the projection heads and learnable temperature."""
        # Mocks setup similar to forward test
        mock_resnet_instance = MagicMock()
        mock_resnet_instance.return_value = torch.randn(self.batch_size, self.image_emb_dim, requires_grad=True)
        mock_resnet.return_value = mock_resnet_instance

        mock_bert_instance = MagicMock()
        mock_bert_output = MagicMock()
        mock_bert_output.last_hidden_state = torch.randn(self.batch_size, self.seq_length, self.text_emb_dim, requires_grad=True)
        mock_bert_instance.return_value = mock_bert_output
        mock_bert.from_pretrained.return_value = mock_bert_instance

        model = CLIPModel(self.image_emb_dim, self.text_emb_dim, self.proj_dim).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
        dummy_images = torch.randn(self.batch_size, 3, self.image_size, self.image_size).to(self.device)
        dummy_input_ids = torch.randint(0, 1000, (self.batch_size, self.seq_length)).to(self.device)
        dummy_mask = torch.ones((self.batch_size, self.seq_length)).to(self.device)
        
        img_embeds, text_embeds = model(dummy_images, dummy_input_ids, dummy_mask)
        loss = contrastive_loss(img_embeds, text_embeds, model.logit_scale)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Check if gradients exist for projection heads
        self.assertIsNotNone(model.image_projection.projection.weight.grad)
        self.assertIsNotNone(model.text_projection.projection.weight.grad)
        
        # Check if logit_scale (temperature) has gradient
        self.assertIsNotNone(model.logit_scale.grad)

if __name__ == '__main__':
    unittest.main()