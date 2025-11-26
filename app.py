import os
from dataclasses import dataclass, asdict
from typing import List, Optional

import pandas as pd
import streamlit as st
from openai import OpenAI, OpenAIError


@dataclass
class Resource:
    name: str
    category: str
    url: str
    description: str
    difficulty: Optional[str] = None
    tags: Optional[List[str]] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tags"] = ", ".join(self.tags) if self.tags else ""
        return data


RESOURCES: List[Resource] = [
    Resource(
        name="Tinkercad",
        category="전자회로 실습",
        url="https://www.tinkercad.com/users/itMEfvBw4mA",
        description="브라우저에서 사용할 수 있는 3D 회로 설계 및 시뮬레이션 도구.",
        difficulty="Beginner",
        tags=["전자회로", "시뮬레이터", "무료"],
    ),
    Resource(
        name="Falstad Circuit Simulator",
        category="전자회로 실습",
        url="https://falstad.com/circuit/",
        description="실시간으로 회로 동작을 확인할 수 있는 대화형 회로 시뮬레이터.",
        difficulty="Intermediate",
        tags=["전자회로", "시뮬레이터", "웹"],
    ),
    Resource(
        name="EasyEDA",
        category="전자회로 실습",
        url="https://easyeda.com",
        description="PCB 설계와 회로 시뮬레이션을 지원하는 클라우드 기반 전자 설계 도구.",
        difficulty="Intermediate",
        tags=["PCB", "EDA", "협업"],
    ),
    Resource(
        name="Google Colab",
        category="코딩 실습",
        url="https://colab.research.google.com",
        description="브라우저에서 Python 코드를 실행할 수 있는 Jupyter 기반 환경.",
        difficulty="Beginner",
        tags=["Python", "Machine Learning", "무료"],
    ),
    Resource(
        name="Arduino Web Editor",
        category="코딩 실습",
        url="https://create.arduino.cc/editor",
        description="아두이노 보드를 위한 온라인 코드 편집기 및 플래시 도구.",
        difficulty="Beginner",
        tags=["Arduino", "임베디드"],
    ),
    Resource(
        name="Replit",
        category="코딩 실습",
        url="https://replit.com",
        description="다양한 언어를 지원하는 협업형 온라인 개발 환경.",
        difficulty="Beginner",
        tags=["다중언어", "협업", "클라우드 IDE"],
    ),
    Resource(
        name="Programiz Online Compiler",
        category="코딩 실습",
        url="https://www.programiz.com/python-programming/online-compiler/",
        description="Python 학습자용 예제와 온라인 컴파일러를 제공.",
        difficulty="Beginner",
        tags=["Python", "학습"],
    ),
    Resource(
        name="Codecademy",
        category="코딩 실습",
        url="https://www.codecademy.com/",
        description="인터랙티브 레슨과 실습 문제를 제공하는 프로그래밍 학습 플랫폼.",
        difficulty="Beginner",
        tags=["코스", "인터랙티브", "프로그래밍"],
    ),
    Resource(
        name="Baekjoon Online Judge",
        category="코딩 실습",
        url="https://www.acmicpc.net/",
        description="다양한 난이도의 알고리즘 문제를 제공하는 온라인 저지.",
        difficulty="Advanced",
        tags=["알고리즘", "문제풀이", "경진대회"],
    ),
    Resource(
        name="freeCodeCamp",
        category="코딩 실습",
        url="https://www.freecodecamp.org/",
        description="웹 개발 중심의 무료 교육과 프로젝트 기반 학습을 제공.",
        difficulty="Beginner",
        tags=["웹", "무료", "프로젝트"],
    ),
    Resource(
        name="Arduino Forum",
        category="커뮤니티",
        url="https://forum.arduino.cc/",
        description="아두이노 관련 질문과 프로젝트 정보를 공유하는 공식 커뮤니티.",
        difficulty=None,
        tags=["Arduino", "커뮤니티", "Q&A"],
    ),
    Resource(
        name="Reddit r/arduino",
        category="커뮤니티",
        url="https://www.reddit.com/r/arduino/",
        description="전 세계 사용자들의 아두이노 프로젝트와 아이디어를 공유하는 포럼.",
        difficulty=None,
        tags=["Arduino", "커뮤니티", "프로젝트"],
    ),
    Resource(
        name="모두의아두이노",
        category="부품 구매",
        url="https://www.moduino.co.kr/",
        description="아두이노 및 다양한 전자 부품, 센서 모듈, DIY 키트를 판매하는 온라인 스토어.",
        difficulty=None,
        tags=["아두이노", "전자 부품", "키트", "센서"],
    ),
    Resource(
        name="디지키",
        category="부품 구매",
        url="https://www.digikey.kr/",
        description="다양한 전자 부품과 반도체를 글로벌하게 제공하는 대형 유통업체.",
        difficulty=None,
        tags=["전자 부품", "반도체", "회로", "글로벌"],
    ),
    Resource(
        name="비피랩",
        category="부품 구매",
        url="https://www.bplab.co.kr/",
        description="전자 부품, 개발 보드, 센서 모듈을 판매하는 국내 전자 부품 쇼핑몰.",
        difficulty=None,
        tags=["전자 부품", "개발 보드", "센서", "모듈"],
    ),
    Resource(
        name="이엘사이언스",
        category="부품 구매",
        url="https://www.elscience.co.kr/",
        description="과학 실험 키트 및 교육용 전자 부품을 제공하는 사이트.",
        difficulty=None,
        tags=["과학 실험", "전자 부품", "교육", "키트"],
    ),
]


def load_openai_api_key() -> Optional[str]:
    api_key: Optional[str] = None
    try:
        api_key = st.secrets["openai"]["api_key"]  # type: ignore[index]
    except Exception:
        api_key = os.getenv("OPENAI_API_KEY")
    return api_key


def make_openai_client() -> Optional[OpenAI]:
    api_key = load_openai_api_key()
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def render_header():
    st.set_page_config(page_title="IT Practice Hub", page_icon="🧪", layout="wide")
    st.title("IT Practice Hub")
    st.caption("IT 실습 & 정보 사이트를 한눈에 확인하고, GPT에게 즉시 질문해 보세요.")


def render_filters(resource_df: pd.DataFrame) -> pd.DataFrame:
    categories = ["전체"] + sorted(resource_df["category"].unique().tolist())
    selected_category = st.selectbox("카테고리 선택", categories, index=0)

    tag_options = sorted(
        {tag for tags in resource_df["tags"] if tags for tag in tags.split(", ")}
    )
    selected_tags = st.multiselect("태그 필터", tag_options)

    filtered_df = resource_df.copy()

    if selected_category != "전체":
        filtered_df = filtered_df[filtered_df["category"] == selected_category]

    if selected_tags:
        filtered_df = filtered_df[
            filtered_df["tags"].apply(
                lambda tags: all(tag in tags.split(", ") for tag in selected_tags)
                if tags
                else False
            )
        ]

    search_keyword = st.text_input("키워드 검색 (사이트명, 설명)")
    if search_keyword:
        search_keyword_lower = search_keyword.lower()
        mask = (
            filtered_df["name"].str.lower().str.contains(search_keyword_lower)
            | filtered_df["description"].str.lower().str.contains(search_keyword_lower)
        )
        filtered_df = filtered_df[mask]

    return filtered_df


def render_resource_cards(filtered_df: pd.DataFrame):
    st.subheader("추천 사이트")
    if filtered_df.empty:
        st.info("조건에 맞는 사이트가 없습니다. 필터를 조정해 보세요.")
        return

    cols = st.columns(2)
    for idx, (_, resource) in enumerate(filtered_df.iterrows()):
        with cols[idx % 2]:
            st.markdown(f"### {resource['name']}")
            st.markdown(resource["description"])
            st.markdown(f"- 분류: `{resource['category']}`")
            if resource["difficulty"]:
                st.markdown(f"- 난이도: `{resource['difficulty']}`")
            if resource["tags"]:
                st.markdown(f"- 태그: `{resource['tags']}`")
            st.link_button("사이트 이동", resource["url"])


def render_download_section(resource_df: pd.DataFrame):
    csv_data = resource_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="데이터 다운로드 (CSV)",
        data=csv_data,
        file_name="resources.csv",
        mime="text/csv",
    )


def render_gpt_section(client: Optional[OpenAI]):
    st.subheader("GPT에게 질문하기")
    st.caption("실습 중 궁금한 점이나 해결하고 싶은 문제를 입력해 보세요.")

    if client is None:
        st.warning("OpenAI API 키가 설정되지 않았습니다. 설정 파일 또는 환경 변수를 확인하세요.")
        return

    user_question = st.text_area("질문 입력", height=150, placeholder="질문을 입력하세요.")
    if st.button("질문 보내기"):
        if not user_question.strip():
            st.error("질문 내용을 입력해 주세요.")
            return

        with st.spinner("GPT가 답변을 작성 중입니다..."):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "user", "content": user_question.strip()}
                    ],
                )
            except OpenAIError as exc:
                st.error(f"오류가 발생했습니다: {exc}")
                return

        answer = response.choices[0].message.content if response.choices else None
        if not answer:
            st.error("응답을 받지 못했습니다. 잠시 후 다시 시도해 주세요.")
            return

        st.success("GPT의 답변")
        st.write(answer)


def main():
    render_header()

    resource_df = pd.DataFrame([r.to_dict() for r in RESOURCES])

    filtered_df = render_filters(resource_df)
    render_resource_cards(filtered_df)
    render_download_section(resource_df)

    st.divider()
    client = make_openai_client()
    render_gpt_section(client)

    st.divider()
    st.info(
        "외부 사이트 연결 실패 시에는 네트워크 상태를 확인하고 새로고침 후 다시 시도해 보세요."
    )


if __name__ == "__main__":
    main()

