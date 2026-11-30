import pickle
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

from t2c_reid.data import ReIDSample
from t2c_reid.datasets import (
    IdentityBalancedBatchSampler,
    ReIDImageBatch,
    ReIDImageDataset,
    ReIDImageDatasetConfig,
    ReIDImageRecord,
    ReIDMetadataDataset,
    ReIDMetadataDatasetConfig,
    RustReIDBatchCollator,
    build_camera_id_map,
    build_person_id_map,
    collate_reid_batches,
)
from t2c_reid.transforms import ImageTransformConfig


class _PickleableImageProcessor:
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)


class ReIDImageDatasetTest(unittest.TestCase):
    def test_reid_image_dataset_returns_remapped_and_original_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "0002_c3s1_000551_01.jpg"
            Image.new("RGB", (2, 2), color="red").save(image_path)
            sample = ReIDSample(image_path, 42, 7, "market1501", "train")
            dataset = ReIDImageDataset(_dataset_config([sample], {42: 0}, {7: 0}))

            batch = dataset[0]

        self.assertTrue(torch.equal(batch.image, torch.ones(3, 2, 2)))
        self.assertEqual(batch.person_id, 0)
        self.assertEqual(batch.camera_id, 0)
        self.assertEqual(batch.original_person_id, 42)
        self.assertEqual(batch.original_camera_id, 7)

    def test_build_index_maps_sorts_unique_values(self):
        samples = [
            ReIDSample(Path("a.jpg"), 9, 3, "market1501", "train"),
            ReIDSample(Path("b.jpg"), 4, 1, "market1501", "train"),
        ]

        self.assertEqual(build_person_id_map(samples), {4: 0, 9: 1})
        self.assertEqual(build_camera_id_map(samples), {1: 0, 3: 1})

    def test_collate_reid_batches_stacks_images_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = _sample(Path(tmp) / "a.jpg", 9, 3)
            second = _sample(Path(tmp) / "b.jpg", 4, 1)
            dataset = ReIDImageDataset(
                _dataset_config([first, second], {4: 0, 9: 1}, {1: 0, 3: 1})
            )

            batch = collate_reid_batches([dataset[0], dataset[1]])

        self.assertEqual(batch.images.shape, (2, 3, 2, 2))
        self.assertTrue(torch.equal(batch.person_ids, torch.tensor([1, 0])))
        self.assertTrue(torch.equal(batch.camera_ids, torch.tensor([1, 0])))
        self.assertEqual(batch.original_person_ids, (9, 4))
        self.assertEqual(batch.original_camera_ids, (3, 1))

    def test_native_batch_collator_preserves_order_shape_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = _sample(Path(tmp) / "a.jpg", 9, 3)
            second = _sample(Path(tmp) / "b.jpg", 4, 1)
            dataset = ReIDMetadataDataset(
                ReIDMetadataDatasetConfig(
                    [first, second],
                    {4: 0, 9: 1},
                    {1: 0, 3: 1},
                    _native_transform_config(),
                )
            )
            collator = RustReIDBatchCollator(dataset.transform_config)

            batch = collator([dataset[0], dataset[1]])

        self.assertEqual(batch.images.shape, (2, 3, 4, 2))
        self.assertEqual(batch.images.dtype, torch.float32)
        self.assertTrue(batch.images.is_contiguous())
        self.assertTrue(torch.equal(batch.person_ids, torch.tensor([1, 0])))
        self.assertTrue(torch.equal(batch.camera_ids, torch.tensor([1, 0])))
        self.assertEqual(batch.original_person_ids, (9, 4))
        self.assertEqual(batch.original_camera_ids, (3, 1))

    def test_native_eval_collator_does_not_advance_torch_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = _sample(Path(tmp) / "a.jpg", 9, 3)
            config = _native_transform_config()
            dataset = ReIDMetadataDataset(
                ReIDMetadataDatasetConfig([sample], {9: 0}, {3: 0}, config)
            )
            torch.manual_seed(123)
            before = torch.get_rng_state().clone()

            RustReIDBatchCollator(config)([dataset[0]])

            self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_native_train_collator_replays_fixed_torch_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = _sample(Path(tmp) / "a.jpg", 9, 3)
            config = _native_transform_config(training=True)
            dataset = ReIDMetadataDataset(
                ReIDMetadataDatasetConfig([sample], {9: 0}, {3: 0}, config)
            )
            collator = RustReIDBatchCollator(config)

            torch.manual_seed(123)
            first = collator([dataset[0]]).images.clone()
            torch.manual_seed(123)
            second = collator([dataset[0]]).images.clone()

        self.assertTrue(torch.equal(first, second))

    def test_native_collator_is_spawn_pickleable_and_reports_corrupt_path(self):
        config = _native_transform_config()
        collator = RustReIDBatchCollator(config)
        restored = pickle.loads(pickle.dumps(collator))
        self.assertEqual(restored, collator)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jpg"
            path.write_bytes(b"not an image")
            record = ReIDImageRecord(str(path), 0, 0, 1, 1)
            with self.assertRaisesRegex(OSError, "broken.jpg"):
                collator([record])

    def test_native_collator_runs_in_spawn_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = [
                _sample(Path(tmp) / "a.jpg", 9, 3),
                _sample(Path(tmp) / "b.jpg", 4, 1),
            ]
            config = _native_transform_config()
            dataset = ReIDMetadataDataset(
                ReIDMetadataDatasetConfig(samples, {4: 0, 9: 1}, {1: 0, 3: 1}, config)
            )
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=2,
                num_workers=2,
                persistent_workers=True,
                prefetch_factor=2,
                collate_fn=RustReIDBatchCollator(config),
            )

            batch = next(iter(loader))

        self.assertEqual(batch.images.shape, (2, 3, 4, 2))
        self.assertEqual(set(batch.original_person_ids), {4, 9})

    @unittest.skipUnless(
        torch.cuda.is_available(), "pin_memory requires a CUDA runtime"
    )
    def test_reid_batch_pin_memory_pins_tensor_fields(self):
        batch = ReIDImageBatch(
            images=torch.ones(1, 3, 2, 2),
            person_ids=torch.tensor([1]),
            camera_ids=torch.tensor([2]),
            original_person_ids=(10,),
            original_camera_ids=(20,),
        )

        pinned = batch.pin_memory()

        self.assertTrue(pinned.images.is_pinned())
        self.assertTrue(pinned.person_ids.is_pinned())
        self.assertTrue(pinned.camera_ids.is_pinned())
        self.assertEqual(pinned.original_person_ids, (10,))

    def test_native_pipeline_rejects_non_finite_erasing_ranges(self):
        from t2c_reid.native import native_extension

        with self.assertRaisesRegex(ValueError, "erase_scale"):
            ImageTransformConfig(
                image_size=(4, 2),
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                erase_scale=(float("nan"), 0.2),
            )
        with self.assertRaisesRegex(ValueError, "erase_ratio"):
            native_extension.load_image_batch(
                ["unused.jpg"],
                0,
                4,
                2,
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                True,
                0.5,
                [0.2, 0.2, 0.2, 0.05],
                1,
                0.5,
                [0.02, 0.2],
                [0.3, float("inf")],
                0.0,
                1,
            )
        with self.assertRaisesRegex(ValueError, "grayscale_prob"):
            ImageTransformConfig(
                image_size=(4, 2),
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                grayscale_prob=1.5,
            )

    def test_native_abi_version_is_bumped_to_4(self):
        from t2c_reid.native import (
            EXPECTED_NATIVE_ABI_VERSION,
            NATIVE_ABI_VERSION,
            native_extension,
        )

        self.assertEqual(EXPECTED_NATIVE_ABI_VERSION, 4)
        self.assertEqual(NATIVE_ABI_VERSION, 4)
        self.assertEqual(native_extension.NATIVE_ABI_VERSION, 4)
        self.assertEqual(native_extension.native_version()[1], 4)

    def test_clothes_color_validation_in_python_and_rust(self):
        from t2c_reid.native import native_extension

        for bad_jitter in ((0.1, 0.1, 0.1), (-0.1, 0.1, 0.1, 0.1), (0.1, 0.1, 0.1, 0.6)):
            with self.subTest(kind="jitter", value=bad_jitter):
                with self.assertRaisesRegex(ValueError, "clothes_color_jitter"):
                    ImageTransformConfig(
                        image_size=(40, 8),
                        mean=(0.5, 0.5, 0.5),
                        std=(0.5, 0.5, 0.5),
                        training=True,
                        clothes_color_jitter=bad_jitter,  # type: ignore[arg-type]
                    )
                with self.assertRaisesRegex(ValueError, "clothes_color_jitter"):
                    native_extension.load_image_batch(
                        ["unused.jpg"],
                        0,
                        40,
                        8,
                        [0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        True,
                        0.0,
                        [0.0, 0.0, 0.0, 0.0],
                        0,
                        0.0,
                        [0.02, 0.2],
                        [0.3, 3.3],
                        0.0,
                        1,
                        [0.0, 1.0],
                        list(bad_jitter),
                        0.0,
                        [0.22, 0.90],
                    )

        for bad_prob in (-0.1, 1.1, float("nan")):
            with self.subTest(kind="grayscale_prob", value=bad_prob):
                with self.assertRaisesRegex(ValueError, "clothes_grayscale_prob"):
                    ImageTransformConfig(
                        image_size=(40, 8),
                        mean=(0.5, 0.5, 0.5),
                        std=(0.5, 0.5, 0.5),
                        training=True,
                        clothes_grayscale_prob=bad_prob,
                    )
                with self.assertRaisesRegex(ValueError, "clothes_grayscale_prob"):
                    native_extension.load_image_batch(
                        ["unused.jpg"],
                        0,
                        40,
                        8,
                        [0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        True,
                        0.0,
                        [0.0, 0.0, 0.0, 0.0],
                        0,
                        0.0,
                        [0.02, 0.2],
                        [0.3, 3.3],
                        0.0,
                        1,
                        [0.0, 1.0],
                        None,
                        bad_prob,
                        [0.22, 0.90],
                    )

        for height, bad_range in ((40, (0.9, 0.2)), (4, (0.4, 0.6))):
            with self.subTest(kind="y_range", height=height, value=bad_range):
                with self.assertRaisesRegex(ValueError, "clothes_color_y_range"):
                    ImageTransformConfig(
                        image_size=(height, 8),
                        mean=(0.5, 0.5, 0.5),
                        std=(0.5, 0.5, 0.5),
                        training=True,
                        clothes_color_y_range=bad_range,
                    )
                with self.assertRaisesRegex(ValueError, "clothes_color_y_range"):
                    native_extension.load_image_batch(
                        ["unused.jpg"],
                        0,
                        height,
                        8,
                        [0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        True,
                        0.0,
                        [0.0, 0.0, 0.0, 0.0],
                        0,
                        0.0,
                        [0.02, 0.2],
                        [0.3, 3.3],
                        0.0,
                        1,
                        [0.0, 1.0],
                        None,
                        0.0,
                        list(bad_range),
                    )

    def test_torso_color_aug_disabled_is_bitwise_identical_and_zero_rng_overhead(self):
        class Processor:
            image_mean = (0.5, 0.5, 0.5)
            image_std = (0.5, 0.5, 0.5)

        from t2c_reid.transforms import Siglip2TrainImageTransform

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "colorful.png"
            Image.new("RGB", (16, 32), color=(210, 45, 95)).save(path)
            with Image.open(path) as pil:
                rgb = pil.convert("RGB")
            record = ReIDImageRecord(str(path), 0, 0, 0, 0)

            base = Siglip2TrainImageTransform(
                Processor(),
                image_size=(32, 16),
                flip_prob=0.5,
                color_jitter=(0.2, 0.2, 0.2, 0.05),
                crop_padding=4,
                erase_prob=0.8,
            )
            explicit_zero = Siglip2TrainImageTransform(
                Processor(),
                image_size=(32, 16),
                flip_prob=0.5,
                color_jitter=(0.2, 0.2, 0.2, 0.05),
                crop_padding=4,
                erase_prob=0.8,
                clothes_color_jitter=(0.0, 0.0, 0.0, 0.0),
                clothes_grayscale_prob=0.0,
                clothes_color_y_range=(0.22, 0.90),
            )
            torch.manual_seed(999)
            py_base = base(rgb)
            rng_after_base = torch.get_rng_state()
            torch.manual_seed(999)
            py_zero = explicit_zero(rgb)
            rng_after_zero = torch.get_rng_state()
            self.assertTrue(torch.equal(py_base, py_zero))
            self.assertTrue(torch.equal(rng_after_base, rng_after_zero))

            torch.manual_seed(999)
            rs_base = RustReIDBatchCollator(base.native_config)([record]).images
            torch.manual_seed(999)
            rs_zero = RustReIDBatchCollator(explicit_zero.native_config)([record]).images
            self.assertTrue(torch.equal(rs_base, rs_zero))

    def test_torso_color_and_grayscale_protect_head_and_feet_in_python_and_rust(self):
        from t2c_reid.transforms import Siglip2TrainImageTransform

        height, width = 50, 20
        y_range = (0.22, 0.90)
        y_start, y_end = round(y_range[0] * height), round(y_range[1] * height)
        self.assertEqual((y_start, y_end), (11, 45))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "person.png"
            Image.new("RGB", (width, height), color=(220, 35, 90)).save(path)
            with Image.open(path) as pil:
                rgb = pil.convert("RGB")
            record = ReIDImageRecord(str(path), 0, 0, 0, 0)

            base = Siglip2TrainImageTransform(
                _PickleableImageProcessor(),
                image_size=(height, width),
                flip_prob=0.0,
                color_jitter=(0.0, 0.0, 0.0, 0.0),
                crop_padding=4,
                erase_prob=0.0,
            )
            torso = Siglip2TrainImageTransform(
                _PickleableImageProcessor(),
                image_size=(height, width),
                flip_prob=0.0,
                color_jitter=(0.0, 0.0, 0.0, 0.0),
                crop_padding=4,
                erase_prob=0.0,
                clothes_color_jitter=(0.35, 0.35, 0.5, 0.4),
                clothes_grayscale_prob=1.0,
                clothes_color_y_range=y_range,
            )
            # Both transform and Rust collator must stay pickleable for Windows workers.
            self.assertEqual(
                pickle.loads(pickle.dumps(RustReIDBatchCollator(torso.native_config))),
                RustReIDBatchCollator(torso.native_config),
            )
            unpickled_torso = pickle.loads(pickle.dumps(torso))

            torch.manual_seed(42)
            py_base = base(rgb)
            torch.manual_seed(42)
            py_torso = unpickled_torso(rgb)
            self.assertTrue(torch.equal(py_torso[:, :y_start, :], py_base[:, :y_start, :]))
            self.assertTrue(torch.equal(py_torso[:, y_end:, :], py_base[:, y_end:, :]))
            # Inside torso band, grayscale p=1.0 equates all 3 channels and modifies color.
            self.assertTrue(torch.equal(py_torso[0, y_start:y_end], py_torso[1, y_start:y_end]))
            self.assertTrue(torch.equal(py_torso[1, y_start:y_end], py_torso[2, y_start:y_end]))
            self.assertFalse(torch.equal(py_torso[:, y_start:y_end], py_base[:, y_start:y_end]))

            torch.manual_seed(42)
            rs_base = RustReIDBatchCollator(base.native_config)([record]).images[0]
            torch.manual_seed(42)
            rs_torso = RustReIDBatchCollator(torso.native_config)([record]).images[0]
            self.assertTrue(torch.equal(rs_torso[:, :y_start, :], rs_base[:, :y_start, :]))
            self.assertTrue(torch.equal(rs_torso[:, y_end:, :], rs_base[:, y_end:, :]))
            self.assertTrue(torch.equal(rs_torso[0, y_start:y_end], rs_torso[1, y_start:y_end]))
            self.assertTrue(torch.equal(rs_torso[1, y_start:y_end], rs_torso[2, y_start:y_end]))
            self.assertFalse(torch.equal(rs_torso[:, y_start:y_end], rs_base[:, y_start:y_end]))

    def test_erase_y_range_validation_in_python_and_rust(self):
        from t2c_reid.native import native_extension

        invalid_cases = [
            (40, (0.2,)),
            (40, (0.1, 0.5, 0.9)),
            (40, (float("nan"), 0.8)),
            (40, (0.2, float("inf"))),
            (40, (float("-inf"), 0.8)),
            (40, (-0.1, 0.5)),
            (40, (0.2, 1.1)),
            (40, (0.5, 0.5)),
            (40, (0.8, 0.2)),
            (4, (0.0, 0.1)),
            (4, (0.9, 1.0)),
            (4, (0.4, 0.6)),
        ]
        for height, erase_y_range in invalid_cases:
            with self.subTest(backend="python", height=height, erase_y_range=erase_y_range):
                with self.assertRaisesRegex(ValueError, "erase_y_range"):
                    ImageTransformConfig(
                        image_size=(height, 4),
                        mean=(0.5, 0.5, 0.5),
                        std=(0.5, 0.5, 0.5),
                        training=True,
                        erase_y_range=erase_y_range,  # type: ignore[arg-type]
                    )
            with self.subTest(backend="rust", height=height, erase_y_range=erase_y_range):
                with self.assertRaisesRegex(ValueError, "erase_y_range"):
                    native_extension.load_image_batch(
                        ["unused.jpg"],
                        0,
                        height,
                        4,
                        [0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        True,
                        0.0,
                        [0.0, 0.0, 0.0, 0.0],
                        0,
                        0.5,
                        [0.02, 0.2],
                        [0.3, 3.3],
                        0.0,
                        1,
                        list(erase_y_range),
                    )
        with self.assertRaisesRegex(ValueError, "erase_y_range"):
            ImageTransformConfig(
                image_size=(40, 4),
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
                erase_y_range=(False, True),  # type: ignore[arg-type]
            )

    def test_native_load_image_batch_defaults_erase_y_range_for_legacy_callers(self):
        from t2c_reid.native import native_extension

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "white.png"
            Image.new("RGB", (16, 32), color=(255, 255, 255)).save(path)
            legacy_15_args = torch.from_numpy(
                native_extension.load_image_batch(
                    [str(path)],
                    42,
                    32,
                    16,
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    True,
                    0.5,
                    [0.2, 0.2, 0.2, 0.05],
                    2,
                    1.0,
                    [0.05, 0.3],
                    [0.3, 3.3],
                    0.0,
                    1,
                )
            )
            explicit_positional = torch.from_numpy(
                native_extension.load_image_batch(
                    [str(path)],
                    42,
                    32,
                    16,
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    True,
                    0.5,
                    [0.2, 0.2, 0.2, 0.05],
                    2,
                    1.0,
                    [0.05, 0.3],
                    [0.3, 3.3],
                    0.0,
                    1,
                    [0.0, 1.0],
                )
            )
            explicit_keyword = torch.from_numpy(
                native_extension.load_image_batch(
                    [str(path)],
                    42,
                    32,
                    16,
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    True,
                    0.5,
                    [0.2, 0.2, 0.2, 0.05],
                    2,
                    1.0,
                    [0.05, 0.3],
                    [0.3, 3.3],
                    0.0,
                    threads=1,
                    erase_y_range=(0.0, 1.0),
                )
            )

        self.assertTrue(torch.equal(legacy_15_args, explicit_positional))
        self.assertTrue(torch.equal(legacy_15_args, explicit_keyword))

    def test_torso_biased_erasing_protects_outside_band_in_python_and_rust(self):
        class Processor:
            image_mean = (0.5, 0.5, 0.5)
            image_std = (0.5, 0.5, 0.5)

        from t2c_reid.transforms import Siglip2TrainImageTransform

        height, width = 50, 25
        y_range = (0.22, 0.85)
        y_start = round(y_range[0] * height)
        y_end = round(y_range[1] * height)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "white.png"
            Image.new("RGB", (width, height), color=(255, 255, 255)).save(path)
            transform = Siglip2TrainImageTransform(
                Processor(),
                image_size=(height, width),
                flip_prob=0.0,
                color_jitter=(0.0, 0.0, 0.0, 0.0),
                crop_padding=0,
                erase_prob=1.0,
                erase_scale=(0.05, 0.40),
                erase_ratio=(0.3, 3.3),
                erase_y_range=y_range,
            )
            collator = RustReIDBatchCollator(transform.native_config)
            self.assertEqual(pickle.loads(pickle.dumps(collator)), collator)
            record = ReIDImageRecord(str(path), 0, 0, 0, 0)

            python_erased = 0
            rust_erased = 0
            with Image.open(path) as pil_image:
                rgb_image = pil_image.convert("RGB")
            for trial in range(40):
                torch.manual_seed(100 + trial)
                py_img = transform(rgb_image)
                self.assertTrue(bool(torch.all(py_img[:, :y_start, :] == 1.0)))
                self.assertTrue(bool(torch.all(py_img[:, y_end:, :] == 1.0)))
                if bool(torch.any(py_img[:, y_start:y_end, :] == 0.0)):
                    python_erased += 1

                torch.manual_seed(100 + trial)
                rs_img = collator([record]).images[0]
                self.assertTrue(bool(torch.all(rs_img[:, :y_start, :] == 1.0)))
                self.assertTrue(bool(torch.all(rs_img[:, y_end:, :] == 1.0)))
                if bool(torch.any(rs_img[:, y_start:y_end, :] == 0.0)):
                    rust_erased += 1

        self.assertGreaterEqual(python_erased, 35)
        self.assertGreaterEqual(rust_erased, 35)

    def test_torso_biased_erasing_exact_boundary_parity_between_python_and_rust(self):
        class Processor:
            image_mean = (0.5, 0.5, 0.5)
            image_std = (0.5, 0.5, 0.5)

        from t2c_reid.transforms import Siglip2TrainImageTransform

        # Banker's rounding on .5 ties: round(0.35 * 10) = 4, round(0.75 * 10) = 8.
        # region_h = 4, width = 10 -> region_area = 40.
        # scale=(1.0, 1.0), ratio=(0.4, 0.4) -> erase_h = 4, erase_w = 10 (exact full band).
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "white.png"
            Image.new("RGB", (10, 10), color=(255, 255, 255)).save(path)
            transform = Siglip2TrainImageTransform(
                Processor(),
                image_size=(10, 10),
                flip_prob=0.0,
                color_jitter=(0.0, 0.0, 0.0, 0.0),
                crop_padding=0,
                erase_prob=1.0,
                erase_scale=(1.0, 1.0),
                erase_ratio=(0.4, 0.4),
                erase_y_range=(0.35, 0.75),
            )
            with Image.open(path) as pil_image:
                python_image = transform(pil_image.convert("RGB"))
            native_image = RustReIDBatchCollator(transform.native_config)(
                [ReIDImageRecord(str(path), 0, 0, 0, 0)]
            ).images[0]

        self.assertTrue(torch.equal(python_image, native_image))
        self.assertTrue(bool(torch.all(python_image[:, :4, :] == 1.0)))
        self.assertTrue(bool(torch.all(python_image[:, 4:8, :] == 0.0)))
        self.assertTrue(bool(torch.all(python_image[:, 8:, :] == 1.0)))

    def test_native_and_python_grayscale_replicate_one_channel(self):
        class Processor:
            image_mean = (0.5, 0.5, 0.5)
            image_std = (0.5, 0.5, 0.5)

        from t2c_reid.transforms import Siglip2TrainImageTransform

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "color.png"
            Image.new("RGB", (4, 8), color=(200, 30, 90)).save(path)
            transform = Siglip2TrainImageTransform(
                Processor(),
                image_size=(8, 4),
                flip_prob=0.0,
                color_jitter=(0.0, 0.0, 0.0, 0.0),
                crop_padding=0,
                erase_prob=0.0,
                grayscale_prob=1.0,
            )
            python_image = transform(Image.open(path).convert("RGB"))
            native_image = RustReIDBatchCollator(transform.native_config)(
                [ReIDImageRecord(str(path), 0, 0, 0, 0)]
            ).images[0]

        for image in (python_image, native_image):
            self.assertTrue(torch.equal(image[0], image[1]))
            self.assertTrue(torch.equal(image[1], image[2]))
        self.assertLessEqual(
            float((native_image - python_image).abs().max()), 2.0 / 255.0 + 1e-6
        )

    def test_native_pipeline_decodes_grayscale_and_rgba_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            gray_path = Path(tmp) / "gray.png"
            rgba_path = Path(tmp) / "rgba.png"
            Image.new("L", (2, 2), color=128).save(gray_path)
            Image.new("RGBA", (2, 2), color=(255, 0, 0, 0)).save(rgba_path)
            config = ImageTransformConfig(
                image_size=(2, 2),
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            )
            records = [
                ReIDImageRecord(str(gray_path), 0, 0, 0, 0),
                ReIDImageRecord(str(rgba_path), 1, 1, 1, 1),
            ]

            images = RustReIDBatchCollator(config)(records).images

        self.assertTrue(torch.equal(images[0, 0], images[0, 1]))
        self.assertTrue(torch.equal(images[0, 1], images[0, 2]))
        self.assertTrue(
            torch.allclose(images[1, :, 0, 0], torch.tensor([1.0, -1.0, -1.0]))
        )

    def test_native_eval_resize_stays_within_one_8bit_step(self):
        class Processor:
            image_mean = (0.5, 0.5, 0.5)
            image_std = (0.5, 0.5, 0.5)

        from t2c_reid.transforms import Siglip2ImageTransform

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pattern.png"
            pixels = (
                torch.arange(37 * 19 * 3, dtype=torch.uint8).reshape(19, 37, 3).numpy()
            )
            Image.fromarray(pixels, mode="RGB").save(path)
            transform = Siglip2ImageTransform(Processor(), image_size=(64, 32))
            python_image = transform(Image.open(path).convert("RGB"))
            dataset = ReIDMetadataDataset(
                ReIDMetadataDatasetConfig(
                    [ReIDSample(path, 1, 1, "market1501", "query")],
                    {1: 0},
                    {1: 0},
                    transform.native_config,
                )
            )

            native_image = RustReIDBatchCollator(transform.native_config)(
                [dataset[0]]
            ).images[0]

        difference = (native_image - python_image).abs()
        self.assertLessEqual(float(difference.max()), 2.0 / 255.0 + 1e-6)
        self.assertLess(float(difference.mean()), 0.0025)

    def test_identity_balanced_batch_sampler_groups_positive_and_negative_pairs(self):
        labels = [0, 0, 0, 1, 1, 1, 2, 2]
        sampler = IdentityBalancedBatchSampler(
            labels, batch_size=4, instances_per_identity=2
        )

        batch = next(iter(sampler))
        counts = Counter(labels[index] for index in batch)

        self.assertEqual(len(counts), 2)
        self.assertEqual(set(counts.values()), {2})

    def test_identity_balanced_batch_sampler_rejects_missing_positive_pairs(self):
        labels = [0, 1, 2, 3]

        with self.assertRaises(ValueError):
            IdentityBalancedBatchSampler(labels, batch_size=4, instances_per_identity=2)

    def test_identity_balanced_batch_sampler_does_not_silently_drop_an_identity(self):
        with self.assertRaisesRegex(ValueError, "insufficient identity counts:.*2: 1"):
            IdentityBalancedBatchSampler(
                [0, 0, 1, 1, 2], batch_size=4, instances_per_identity=2
            )


    def test_camera_balanced_sampler_covers_every_camera_of_an_identity(self):
        labels = [0] * 9 + [1] * 6
        cameras = [1] * 7 + [2, 3] + [1, 1, 1, 3, 3, 3]
        sampler = IdentityBalancedBatchSampler(
            labels, batch_size=6, instances_per_identity=3, camera_labels=cameras
        )

        for _ in range(50):
            batch = next(iter(sampler))
            by_identity: dict[int, list[int]] = {}
            for index in batch:
                by_identity.setdefault(labels[index], []).append(cameras[index])
            self.assertEqual(len(batch), len(set(batch)))
            self.assertEqual(sorted(by_identity[0]), [1, 2, 3])
            self.assertEqual(sorted(set(by_identity[1])), [1, 3])

    def test_camera_balanced_sampler_refills_from_cameras_with_images_left(self):
        labels = [0] * 5 + [1] * 4
        cameras = [1, 1, 1, 1, 2] + [1, 2, 1, 2]
        sampler = IdentityBalancedBatchSampler(
            labels, batch_size=8, instances_per_identity=4, camera_labels=cameras
        )

        batch = next(iter(sampler))

        self.assertEqual(len(batch), len(set(batch)))
        self.assertEqual(Counter(labels[index] for index in batch), {0: 4, 1: 4})
        identity0_cameras = sorted(cameras[index] for index in batch if labels[index] == 0)
        self.assertEqual(identity0_cameras, [1, 1, 1, 2])

    def test_camera_balanced_sampler_rejects_misaligned_camera_labels(self):
        with self.assertRaisesRegex(ValueError, "camera_labels"):
            IdentityBalancedBatchSampler(
                [0, 0, 1, 1], batch_size=4, instances_per_identity=2, camera_labels=[1]
            )


def _native_transform_config(*, training: bool = False) -> ImageTransformConfig:
    return ImageTransformConfig(
        image_size=(4, 2),
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        training=training,
        flip_prob=0.5,
        color_jitter=(0.2, 0.2, 0.2, 0.05),
        crop_padding=1,
        erase_prob=0.5,
        erase_scale=(0.02, 0.2),
        erase_ratio=(0.3, 3.3),
    )


def _tensor_transform(image: Image.Image) -> torch.Tensor:
    return torch.ones(3, image.height, image.width)


def _sample(path: Path, person_id: int, camera_id: int) -> ReIDSample:
    Image.new("RGB", (2, 2), color="blue").save(path)
    return ReIDSample(path, person_id, camera_id, "market1501", "train")


def _dataset_config(samples, person_id_map, camera_id_map) -> ReIDImageDatasetConfig:
    return ReIDImageDatasetConfig(
        samples, person_id_map, camera_id_map, _tensor_transform
    )
