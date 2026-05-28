# -*- coding: UTF-8 -*-

from msmodelslim.model.plugin_factory.base_loader import BaseModelAdapterLoader


class Wan2_2AdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.wan2_2.model_adapter:Wan2Point2Adapter"


class Wan2_2T2VAdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.wan2_2.t2v_model_adapter:Wan2_2T2VModelAdapter"


class Wan2_2I2VAdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.wan2_2.i2v_model_adapter:Wan2_2I2VModelAdapter"


class Wan2_2TI2VAdapterLoader(BaseModelAdapterLoader):
    ADAPTER_CLASS_PATH = "msmodelslim.model.wan2_2.ti2v_model_adapter:Wan2_2TI2VModelAdapter"
