from c3po.dataset.hssd_scenesmith_common import get_HSSD_CD_Common, get_SceneSmith_CD_Common
from c3po.dataset.pscd_crop import get_PSCD_Crop
from c3po.dataset.vl_cmu_cd import get_VL_CMU_CD, get_VL_CMU_CD_Raw
from c3po.dataset.pcd import get_pcd_cv, get_pcd_cv_wo_rot
from c3po.dataset.pcd import get_GSV, get_TSUNAMI
from c3po.dataset.coco import get_coco
from c3po.dataset.changesim import get_ChangeSim_Binary, get_ChangeSim_Multi, get_ChangeSim_Semantic

dataset_dict = {
    "VL_CMU_CD": get_VL_CMU_CD,
    'VL_CMU_CD_Raw': get_VL_CMU_CD_Raw,
    'PCD_CV': get_pcd_cv,
    'PCD_CV_woRot': get_pcd_cv_wo_rot,
    'GSV': get_GSV,
    'TSUNAMI': get_TSUNAMI,
    'COCO': get_coco,
    'ChangeSim_Binary': get_ChangeSim_Binary,
    'ChangeSim_Multi': get_ChangeSim_Multi,
    'ChangeSim_Semantic': get_ChangeSim_Semantic,
    'PSCD_Crop': get_PSCD_Crop,
    'HSSD_CD_Common': get_HSSD_CD_Common,
    'SceneSmith_CD_Common': get_SceneSmith_CD_Common,
}
