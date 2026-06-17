from msmodelslim.model.deepseek_v3.model_adapter import DeepSeekV3ModelAdapter
from msmodelslim.utils.logging import logger_setter


@logger_setter("msmodelslim.model.deepseek_v3_1_terminus")
# pylint: disable=too-many-ancestors
class DeepSeekV31TerminusModelAdapter(DeepSeekV3ModelAdapter):
    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'deepseek_v3_1_terminus'
